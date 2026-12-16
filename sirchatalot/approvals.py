'''
Human approval for sensitive agent tools.

When the model calls a tool listed in automation.approval_tools,
the registry does not execute it. Instead ChatManager stores a
pending approval (this collection) and the caller surface asks the
actor (or a master admin) to Approve/Deny:

- Telegram: inline Approve/Deny buttons under the bot's reply.
- Dashboard chat: POST /api/chat/approve with the token.

Only after approval is the tool dispatched (with an approval bypass
so it executes exactly once). Records expire after 24h and a decided
record can never execute twice. Scope checks (which groups the actor
may broadcast to, group ownership for settings) still run inside
the tools themselves at execution time.
'''

import json
import secrets
from datetime import datetime, timedelta, timezone

from sirchatalot.logging_setup import get_logger

logger = get_logger('approvals')

COLLECTION = 'tool_approvals'
TTL_HOURS = 24


def _now() -> datetime:
    return datetime.now(timezone.utc)


async def create(db, *, actor_id: int, tool: str, args: dict,
                 chat_id: int | None = None) -> str:
    token = secrets.token_urlsafe(12)
    now = _now()
    await db.collection(COLLECTION).insert_one({
        '_id': token,
        'tool': tool,
        'args': args if isinstance(args, dict) else {},
        'actor_id': int(actor_id),
        'chat_id': chat_id,
        'status': 'pending',
        'created_at': now,
        'expires_at': now + timedelta(hours=TTL_HOURS),
    })
    return token


async def get(db, token: str) -> dict | None:
    if not token:
        return None
    doc = await db.collection(COLLECTION).find_one({'_id': str(token)})
    if not doc:
        return None
    expires = doc.get('expires_at')
    if doc.get('status') == 'pending' and isinstance(expires, datetime) \
            and expires.tzinfo is not None and expires <= _now():
        doc = dict(doc)
        doc['status'] = 'expired'
    return doc


async def decide(db, token: str, actor_id: int, approve: bool) -> dict | None:
    record = await get(db, token)
    if record is None:
        return None
    if record.get('status') != 'pending':
        record = dict(record)
        record['transitioned'] = False   # already decided: never run twice
        return record
    status = 'approved' if approve else 'denied'
    await db.collection(COLLECTION).update_one(
        {'_id': str(token)},
        {'$set': {'status': status, 'decided_by': int(actor_id),
                  'decided_at': _now()}})
    record = dict(record)
    record['status'] = status
    record['transitioned'] = True
    return record


def describe(record: dict) -> str:
    tool = record.get('tool') or 'tool'
    args = record.get('args') or {}
    preview = json.dumps(args, ensure_ascii=False)[:300]
    return f'Tool "{tool}" wants to run with: {preview}'


async def execute_approved(db, record: dict, *, bot=None, groups=None,
                           center=None, chat=None) -> dict:
    '''Dispatch the approved tool once (approval bypassed). Returns
    {'text': ..., 'images': [...]} for the caller surface to send.'''
    from sirchatalot import automation as automation_mod
    from sirchatalot.tools import ToolContext, registry as tool_registry
    tool = str(record.get('tool') or '')
    actor_id = int(record.get('actor_id') or 0)
    auto = await automation_mod.get_config(db)
    auto['approval_bypass'] = [tool]
    ctx = ToolContext(
        user_id=actor_id,
        db=db,
        groups=groups,
        center=center,
        bot=bot,
        chat_id=record.get('chat_id'),
        automation=auto,
        image_engine=getattr(chat, 'image_engine', None),
        web_search=getattr(chat, 'web_search', None),
        url_opener=getattr(chat, 'url_opener', None),
        files_rag=getattr(chat, 'files_rag', None),
        memory=getattr(chat, 'memory', None),
        is_master=bool(getattr(chat, '_is_master_user', lambda uid: False)(actor_id))
        if chat is not None else False,
    )
    result = await tool_registry.dispatch(
        ctx, tool, json.dumps(record.get('args') or {}))
    # Audit: an approved record can never execute a second time.
    try:
        await db.collection(COLLECTION).update_one(
            {'_id': str(record.get('_id'))},
            {'$set': {'status': 'executed', 'executed_at': _now()}})
    except Exception:
        logger.debug('Could not mark approval executed', exc_info=True)
    return {'text': result.for_model or '', 'images': list(result.images or [])}
