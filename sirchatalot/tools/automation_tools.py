'''
Operator automation tools for the agent loop: broadcast to groups,
schedule a (daily or one-time) group message, and set a group's
welcome — all from chat. These are sensitive actions, so they are
in the approval-required set by default (dashboard → Behaviour →
Automation & Agent tools); the registry pauses them for approval
instead of executing silently. Scope is always enforced here:
broadcasts go through BroadcastService's own role/scope checks,
schedules and welcome changes only touch groups the actor may see
(master = all groups, otherwise owned groups).
'''

from datetime import datetime, timezone

from sirchatalot.logging_setup import get_logger
from sirchatalot.tools import ToolContext, ToolResult, registry

logger = get_logger('automation_tools')


def _unavailable(what: str) -> ToolResult:
    return ToolResult(for_model=f'{what} is not available right now.')


async def _visible_group_ids(ctx: ToolContext) -> set[str]:
    if ctx.groups is None:
        return set()
    try:
        if ctx.is_master:
            groups = await ctx.groups.list_groups(active_only=True)
            return {str(g.get('chat_id') or g.get('_id')) for g in groups}
        master_id = None
        center = getattr(ctx, 'center', None)
        cfg = getattr(center, 'cfg', None)
        if cfg is not None:
            master_id = getattr(cfg.telegram, 'admin_id', None)
        return set(await ctx.groups.visible_group_ids(
            ctx.user_id, master_id))
    except Exception:
        logger.debug('Could not resolve visible groups', exc_info=True)
        return set()


BROADCAST_SCHEMA = {
    'type': 'function',
    'function': {
        'name': 'broadcast_groups',
        'description': 'Send a text message to the specified groups '
                       '(or, when group_ids is empty, to the current '
                       'group / all groups the user is allowed to '
                       'broadcast to). Only groups in the user scope '
                       'are accepted.',
        'parameters': {
            'type': 'object',
            'properties': {
                'message': {'type': 'string',
                            'description': 'Message text to send'},
                'group_ids': {
                    'type': 'array', 'items': {'type': 'string'},
                    'description': 'Target group chat ids '
                                   '(e.g. "-1006067128187"); empty = current group',
                },
            },
            'required': ['message'],
        },
    },
}

SCHEDULE_SCHEMA = {
    'type': 'function',
    'function': {
        'name': 'schedule_message',
        'description': 'Schedule a text message for groups at a '
                       'specific time. With date (YYYY-MM-DD) it fires '
                       'once; without a date it repeats daily.',
        'parameters': {
            'type': 'object',
            'properties': {
                'message': {'type': 'string'},
                'hour': {'type': 'integer', 'description': 'Hour 0-23'},
                'minute': {'type': 'integer', 'description': 'Minute 0-59'},
                'date': {'type': 'string',
                         'description': 'YYYY-MM-DD for a one-time '
                                        'send; empty = daily'},
                'group_ids': {
                    'type': 'array', 'items': {'type': 'string'},
                    'description': 'Target group chat ids; empty = '
                                   'current group if any, else all '
                                   'visible groups',
                },
            },
            'required': ['message', 'hour'],
        },
    },
}

SET_WELCOME_SCHEMA = {
    'type': 'function',
    'function': {
        'name': 'set_group_welcome',
        'description': 'Set (or replace) the welcome message shown '
                       'when a new member joins a group. Variables '
                       '{mention} {first_name} {group_name} '
                       '{member_count} are supported.',
        'parameters': {
            'type': 'object',
            'properties': {
                'text': {'type': 'string',
                         'description': 'Welcome message text'},
                'group_id': {'type': 'string',
                             'description': 'Group chat id; empty = '
                                            'current group'},
                'button_label': {'type': 'string',
                                 'description': 'Inline button label '
                                                '(optional)'},
            },
            'required': ['text'],
        },
    },
}


@registry.register(BROADCAST_SCHEMA)
async def broadcast_groups(ctx: ToolContext, message: str,
                           group_ids: list | None = None) -> ToolResult:
    if ctx.bot is None or ctx.groups is None or ctx.center is None \
            or ctx.db is None:
        return _unavailable('Broadcasting')
    text = str(message or '').strip()
    if not text:
        return ToolResult(for_model='Broadcast message text is empty.')
    targets = [str(x) for x in (group_ids or []) if str(x).strip()]
    if not targets and ctx.chat_id:
        targets = [str(ctx.chat_id)]
    from sirchatalot.broadcasts import BroadcastService
    service = BroadcastService(ctx.db, ctx.groups, ctx.center, ctx.bot)
    result = await service.send(
        actor_id=ctx.user_id, kind='text', text=text[:4000],
        group_ids=targets or None, audience='groups')
    return ToolResult(for_model=f'Broadcast result: {result}')


@registry.register(SCHEDULE_SCHEMA)
async def schedule_message(ctx: ToolContext, message: str, hour: int,
                           minute: int = 0, date: str = '',
                           group_ids: list | None = None) -> ToolResult:
    if ctx.db is None or ctx.groups is None:
        return _unavailable('Scheduling')
    text = str(message or '').strip()
    if not text:
        return ToolResult(for_model='Scheduled message text is empty.')
    try:
        hour = int(hour)
        minute = int(minute or 0)
    except (TypeError, ValueError):
        return ToolResult(for_model='hour/minute must be numbers.')
    if not 0 <= hour <= 23 or not 0 <= minute <= 59:
        return ToolResult(for_model='Invalid hour or minute.')
    run_date = str(date or '').strip()
    if run_date:
        try:
            datetime.strptime(run_date, '%Y-%m-%d')
        except ValueError:
            return ToolResult(for_model='date must be YYYY-MM-DD.')
    targets = [str(x) for x in (group_ids or []) if str(x).strip()]
    if not targets and ctx.chat_id:
        targets = [str(ctx.chat_id)]
    if targets:
        visible = await _visible_group_ids(ctx)
        outside = [t for t in targets if visible and t not in visible]
        if outside:
            return ToolResult(for_model=(
                'Groups outside your scope: ' + ', '.join(outside[:10])))
    from sirchatalot.broadcasts import new_schedule_id
    entry = {
        'id': new_schedule_id(),
        'hour': hour,
        'minute': minute,
        'date': run_date,
        'kind': 'text',
        'media': '',
        'delete_after_seconds': 0,
        'timezone': '',
        'notify_admin': False,
        'ai_prompt': '',
        'text': text[:4000],
        'group_ids': targets,
        'verified_only': not targets,
        'enabled': True,
    }
    await ctx.db.save_scheduled(entry)
    when = (f'{run_date} ' if run_date else 'daily ') + \
        f'at {hour:02d}:{minute:02d}'
    return ToolResult(for_model=(
        f'Scheduled: "{text[:120]}" for {when} to '
        f'{len(targets) or "all visible"} group(s) (id {entry["id"]}).'))


@registry.register(SET_WELCOME_SCHEMA)
async def set_group_welcome(ctx: ToolContext, text: str,
                            group_id: str = '',
                            button_label: str = '') -> ToolResult:
    if ctx.db is None or ctx.groups is None:
        return _unavailable('Welcome settings')
    raw = str(group_id or '').strip() or (str(ctx.chat_id) if ctx.chat_id else '')
    try:
        target = int(raw)
    except (TypeError, ValueError):
        return ToolResult(for_model='No group specified and no current group.')
    group = await ctx.groups.get_group(target)
    if not group:
        return ToolResult(for_model='Group not found.')
    owners = {int(x) for x in (group.get('owner_ids') or [])}
    if not ctx.is_master and ctx.user_id not in owners:
        return ToolResult(for_model=(
            'Only the group owner or master can change this welcome.'))
    welcome_text = str(text or '').strip()
    if not welcome_text:
        return ToolResult(for_model='Welcome text is empty.')
    from sirchatalot import welcome as welcome_mod
    current = await welcome_mod.get_group_welcome(ctx.db, target) or {}
    label = str(button_label or current.get('button_label')
                or welcome_mod.DEFAULT_GROUP_BUTTON).strip()[:64] \
        or welcome_mod.DEFAULT_GROUP_BUTTON
    doc = {'_id': str(target), 'enabled': True,
           'text': welcome_text[:4096], 'button_label': label,
           'media': current.get('media'),
           'updated_at': datetime.now(timezone.utc)}
    await ctx.db.collection(welcome_mod.GROUP_WELCOMES).update_one(
        {'_id': str(target)}, {'$set': doc}, upsert=True)
    return ToolResult(for_model=(
        f'Group welcome updated for {group.get("title") or target}.'))
