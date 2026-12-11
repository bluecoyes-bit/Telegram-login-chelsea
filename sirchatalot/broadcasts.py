'''
Dashboard-only broadcast and scheduled-message features.

Both reuse the existing Telegram bot and MongoDB. They are deliberately not
registered as Telegram slash commands — operators drive them from the
dashboard. Every send is verified and logged; failures are reported as
failures instead of being counted as delivered.
'''

from __future__ import annotations

import asyncio
import secrets
from datetime import datetime

from sirchatalot.commands import ROLE_MASTER
from sirchatalot.logging_setup import get_logger

try:
    from telegram.error import RetryAfter
except Exception:  # pragma: no cover - telegram is a hard dependency
    class RetryAfter(Exception):
        retry_after = 1

logger = get_logger('broadcasts')

MEDIA_METHODS = {
    'text': 'send_message',
    'photo': 'send_photo',
    'video': 'send_video',
    'document': 'send_document',
}


class BroadcastService:
    def __init__(self, db, groups, center, bot):
        self.db = db
        self.groups = groups
        self.center = center
        self.bot = bot

    async def _allowed_group_ids(self, actor_id: int):
        role = await self.center.role_for(actor_id)
        if role == ROLE_MASTER:
            return role, [str(r.get('chat_id') or r.get('_id'))
                          for r in await self.groups.list_groups()]
        return role, await self.groups.visible_group_ids(
            actor_id, self.center.cfg.telegram.admin_id)

    async def _delete_later(self, chat_id, message_id, seconds: float) -> None:
        try:
            await asyncio.sleep(seconds)
            await self.bot.delete_message(chat_id=int(chat_id),
                                          message_id=message_id)
        except Exception:
            logger.debug('Could not auto-delete message %s in %s',
                         message_id, chat_id, exc_info=True)

    async def _send_with_retry(self, method, kwargs):
        '''Send once, honouring Telegram's 429 retry_after with one retry.'''
        try:
            return await method(**kwargs)
        except RetryAfter as exc:
            await asyncio.sleep(min(float(getattr(exc, 'retry_after', 1) or 1), 30))
            return await method(**kwargs)

    async def _all_user_ids(self) -> list[str]:
        '''Everyone who ever started or chatted with the bot (any source).'''
        ids = set()
        for coll in ('users', 'chat_history', 'stats'):
            async for doc in self.db.collection(coll).find({}, {'_id': 1}):
                try:
                    value = int(doc['_id'])
                except (TypeError, ValueError):
                    continue
                if value > 0:
                    ids.add(value)
        return [str(value) for value in sorted(ids)]

    async def send(self, *, actor_id: int, kind: str, text: str,
                   group_ids=None, user_ids=None, all_users=False,
                   media=None, delete_after_seconds: float = 0,
                   audience: str = 'all') -> dict:
        kind = str(kind or 'text').casefold()
        if kind not in MEDIA_METHODS:
            return {'ok': False, 'error': f'Unsupported media type: {kind}'}
        audience = str(audience or 'all').casefold()
        if audience not in ('all', 'groups', 'users'):
            return {'ok': False, 'error': f'Unsupported audience: {audience}'}
        text = str(text or '')
        if not text and kind != 'text':
            text = ''
        role, allowed = await self._allowed_group_ids(actor_id)
        requested = [str(x) for x in (group_ids or []) if str(x).strip()]
        if audience == 'users':
            targets = []
        elif requested:
            out_of_scope = [x for x in requested if x not in allowed]
            if out_of_scope:
                return {'ok': False, 'error': 'Groups outside your scope: '
                        + ', '.join(out_of_scope[:10])}
            targets = requested
        else:
            targets = allowed

        results = []
        for chat_id in targets:
            item = {'target': chat_id, 'kind': 'group'}
            try:
                method = getattr(self.bot, MEDIA_METHODS[kind])
                kwargs = {'chat_id': int(chat_id)}
                if kind == 'text':
                    kwargs['text'] = text
                else:
                    kwargs[kind] = media
                    if text:
                        kwargs['caption'] = text[:1024]
                message = await self._send_with_retry(method, kwargs)
                item['ok'] = True
                item['message_id'] = getattr(message, 'message_id', None)
                if delete_after_seconds and item['message_id']:
                    asyncio.create_task(self._delete_later(
                        chat_id, item['message_id'], float(delete_after_seconds)))
            except Exception as exc:
                item['ok'] = False
                item['error'] = type(exc).__name__
            results.append(item)

        user_results = []
        if audience != 'groups' and (user_ids or all_users):
            if role != ROLE_MASTER:
                return {'ok': False,
                        'error': 'User broadcasts are Master Owner only.'}
            recipients = [str(x) for x in (user_ids or []) if str(x).strip()]
            if all_users and not recipients:
                recipients = await self._all_user_ids()
            for uid in recipients:
                item = {'target': uid, 'kind': 'user'}
                try:
                    method = getattr(self.bot, MEDIA_METHODS[kind])
                    kwargs = {'chat_id': int(uid)}
                    if kind == 'text':
                        kwargs['text'] = text
                    else:
                        kwargs[kind] = media
                        if text:
                            kwargs['caption'] = text[:1024]
                    message = await self._send_with_retry(method, kwargs)
                    item['ok'] = True
                    item['message_id'] = getattr(message, 'message_id', None)
                    if delete_after_seconds and item['message_id']:
                        asyncio.create_task(self._delete_later(
                            uid, item['message_id'], float(delete_after_seconds)))
                except Exception as exc:
                    item['ok'] = False
                    item['error'] = type(exc).__name__
                user_results.append(item)

        all_results = results + user_results
        sent = sum(1 for r in all_results if r['ok'])
        failed = len(all_results) - sent
        await self.db.add_broadcast({
            'actor_id': actor_id,
            'role': role,
            'kind': kind,
            'scope': 'selected' if requested else 'all_authorized',
            'audience': audience,
            'text': text[:4000],
            'delete_after_seconds': float(delete_after_seconds or 0),
            'sent': sent,
            'failed': failed,
            'results': all_results,
        })
        return {
            'ok': bool(all_results) and failed == 0,
            'sent': sent,
            'failed': failed,
            'results': all_results,
            'error': '' if all_results else 'No recipients were selected.',
        }


class ScheduleService:
    '''Minute-resolution scheduler for editable dashboard messages.

    Entries without a ``date`` repeat daily; an entry with a ``date``
    (YYYY-MM-DD) fires once on that day and then disables itself. ``kind``
    and ``media`` mirror broadcast media, ``delete_after_seconds`` schedules
    auto-deletion of the sent post, and ``notify_admin`` pings the operator
    chat after a run.
    '''

    def __init__(self, db, groups, bot, admin_id=None, engine=None,
                 web_search=None):
        self.db = db
        self.groups = groups
        self.bot = bot
        self.admin_id = admin_id
        self.engine = engine
        self.web_search = web_search
        self._task = None

    def start(self):
        if self._task is None:
            self._task = asyncio.create_task(self._loop())

    async def stop(self):
        if self._task is not None:
            self._task.cancel()
            try:
                await self._task
            except asyncio.CancelledError:
                pass
            self._task = None

    async def _loop(self):
        while True:
            await asyncio.sleep(20)
            try:
                await self.tick()
            except asyncio.CancelledError:
                raise
            except Exception:
                logger.debug('Scheduled message tick failed', exc_info=True)

    async def _delete_later(self, chat_id, message_id, seconds: float) -> None:
        try:
            await asyncio.sleep(seconds)
            await self.bot.delete_message(chat_id=int(chat_id),
                                          message_id=message_id)
        except Exception:
            logger.debug('Could not auto-delete scheduled message %s in %s',
                         message_id, chat_id, exc_info=True)

    async def tick(self, now: datetime | None = None) -> int:
        now = now or datetime.now()
        if (await self.db.get_meta('bot_paused')) == '1':
            return 0
        sent = 0
        for entry in await self.db.list_scheduled():
            if not entry.get('enabled', True):
                continue
            try:
                sent += await self._run_entry(entry, now)
            except Exception:
                # One broken entry must never stop the others from firing.
                logger.warning('Scheduled entry %s failed',
                               entry.get('id'), exc_info=True)
        return sent

    async def _generate_text(self, topic: str) -> str | None:
        '''Generate a short group message for an ai_prompt schedule entry.'''
        if self.engine is None:
            return None
        context = ''
        if self.web_search is not None:
            try:
                results = await self.web_search.search(topic)
                snippets = []
                for item in (results or [])[:3]:
                    text = getattr(item, 'snippet', '') or (
                        item.get('snippet', '') if isinstance(item, dict) else '')
                    if text:
                        snippets.append(str(text)[:300])
                if snippets:
                    context = '\nBackground (may be used, verify before quoting):\n' + '\n'.join(snippets)
            except Exception:
                logger.debug('Web context fetch failed for AI schedule', exc_info=True)
        try:
            result = await self.engine.complete([{
                'role': 'user',
                'content': (f'Write one short, friendly Telegram group message on this '
                            f'topic: {topic}{context}\nReply with the message text '
                            f'only, under 600 characters, no markdown fences.'),
            }], max_tokens=500)
        except Exception:
            logger.debug('AI schedule generation failed', exc_info=True)
            return None
        content = result.message.get('content') or ''
        if isinstance(content, list):
            content = ''.join(str(part.get('text') or '') if isinstance(part, dict)
                              else str(part) for part in content)
        text = str(content).strip()
        return text[:2000] or None

    async def _run_entry(self, entry: dict, now: datetime) -> int:
        # Interpret the entry in its own timezone (default: server local).
        tz = None
        zone_name = str(entry.get('timezone') or '')
        if zone_name:
            try:
                from zoneinfo import ZoneInfo
                tz = ZoneInfo(zone_name)
            except Exception:
                logger.warning('Invalid schedule timezone %r, using server time',
                               zone_name)
        moment = now.astimezone(tz) if tz is not None else now
        hour = int(entry.get('hour') or 0)
        minute = int(entry.get('minute') or 0)
        scheduled = moment.replace(hour=hour, minute=minute, second=0,
                                   microsecond=0)
        run_date = str(entry.get('date') or '')
        if run_date:
            try:
                run_day = datetime.strptime(run_date, '%Y-%m-%d').date()
            except ValueError:
                return 0
            scheduled = datetime.combine(run_day, scheduled.timetz().replace(tzinfo=None))
            if tz is not None:
                scheduled = scheduled.replace(tzinfo=tz)
        if scheduled.tzinfo is None and moment.tzinfo is not None:
            scheduled = scheduled.replace(tzinfo=moment.tzinfo)
        delta = (moment - scheduled).total_seconds()
        # Daily entries fire within a 15-minute catch-up grace window (server
        # was down at the exact minute); one-time entries within 24h overdue.
        grace = 86400 if run_date else 900
        if delta < 0 or delta >= grace:
            return 0
        key = (f"sched:{scheduled.date()}:{hour}:{minute}:"
               f"{entry.get('id')}")
        if (await self.db.get_meta(key)) == '1':
            return 0
        await self.db.set_meta(key, '1')
        groups = await self.groups.list_groups()
        targets = [str(g.get('chat_id') or g.get('_id')) for g in groups]
        selected = [str(x) for x in (entry.get('group_ids') or [])]
        if selected:
            targets = [t for t in targets if t in selected]
        elif entry.get('verified_only', True):
            targets = [str(g.get('chat_id') or g.get('_id'))
                       for g in groups if g.get('status') == 'verified']
        kind = str(entry.get('kind') or 'text').casefold()
        if kind not in MEDIA_METHODS:
            kind = 'text'
        entry_sent = 0
        entry_text = str(entry.get('text') or '')
        if entry.get('ai_prompt'):
            generated = await self._generate_text(str(entry['ai_prompt']))
            if generated:
                entry_text = generated
        for chat_id in targets:
            try:
                settings = await self.groups.effective_settings(chat_id)
                if settings.get('bot_muted'):
                    continue
                method = getattr(self.bot, MEDIA_METHODS[kind])
                kwargs = {'chat_id': int(chat_id)}
                text = entry_text
                if kind == 'text':
                    kwargs['text'] = text
                else:
                    kwargs[kind] = entry.get('media')
                    if text:
                        kwargs['caption'] = text[:1024]
                message = await method(**kwargs)
                entry_sent += 1
                delete_after = float(entry.get('delete_after_seconds') or 0)
                message_id = getattr(message, 'message_id', None)
                if delete_after > 0 and message_id:
                    asyncio.create_task(self._delete_later(
                        chat_id, message_id, delete_after))
            except Exception:
                logger.debug('Could not send scheduled message to %s',
                             chat_id, exc_info=True)
        if entry.get('notify_admin') and self.admin_id and entry_sent:
            try:
                await self.bot.send_message(
                    chat_id=int(self.admin_id),
                    text=(f"Scheduled message sent to {entry_sent} group(s): "
                          f"{entry_text[:200]}"))
            except Exception:
                logger.debug('Could not notify admin about scheduled message',
                             exc_info=True)
        if run_date:
            await self.db.save_scheduled({**entry, 'enabled': False})
        return entry_sent


def new_schedule_id() -> str:
    return secrets.token_hex(6)
