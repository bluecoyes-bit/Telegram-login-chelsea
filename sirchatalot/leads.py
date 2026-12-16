'''
Lead qualification ladder (dashboard-controlled, nothing hardcoded).

A lead progresses through stages as the conversation reveals confirmed
steps — talking (1), joined the offer/group (2), deposit/payment done
(3) — plus two flags: dm_nudged (the bot nudged them toward a private
chat) and contained (their objection message was removed by
moderation, so doubts must be answered calmly in the same chat,
never pushed to DM).

Stage labels, detection phrases and the prompt template all live in
the `lead_config` DB setting and are edited in Audience → Lead
Funnel. Detection is plain case-insensitive phrase matching with
word boundaries (phrases are operator text, not regex). State is
stored on the users document as `lead` so it survives restarts and
shows in the dashboard Users list.
'''

import re
from datetime import datetime, timezone

from sirchatalot.logging_setup import get_logger

logger = get_logger('leads')

SETTING_KEY = 'lead_config'
FLAGS = ('joined', 'deposit', 'dm_nudged', 'contained')

DEFAULT_CONFIG = {
    'enabled': True,
    'joined_label': 'Joined',
    'deposit_label': 'Deposit done',
    'joined_patterns': [
        'join kar diya', 'join ho gaya', 'join kar liya',
        'start kar diya', 'start ho gaya',
    ],
    'deposit_patterns': [
        'deposit kar diya', 'deposit ho gaya', 'payment kar diya',
        'payment ho gaya', 'paid kar diya', 'bhej diya',
    ],
    'prompt_template': (
        'Lead state: stage={stage}, joined={joined}, deposit={deposit}.'
        ' A completed rung is done — never ask it again; continue '
        'from the current stage.{contained_note}'
    ),
    'contained_note': (
        ' Their group objection was deleted; answer the doubt calmly '
        'in the same chat, never push them to DM.'
    ),
}


def _clean_phrases(value, fallback):
    if not isinstance(value, list):
        return list(fallback)
    out = []
    for item in value:
        text = str(item or '').strip()
        if text and text not in out:
            out.append(text[:120])
    return out


def normalize(partial: dict | None, base: dict | None = None) -> dict:
    cfg = dict(base or DEFAULT_CONFIG)
    if not isinstance(partial, dict):
        return cfg
    if 'enabled' in partial:
        cfg['enabled'] = bool(partial['enabled'])
    for key in ('joined_label', 'deposit_label', 'prompt_template',
                'contained_note'):
        if key in partial:
            cfg[key] = str(partial[key] or '')[:2000]
    for key in ('joined_patterns', 'deposit_patterns'):
        if key in partial:
            cfg[key] = _clean_phrases(partial[key], cfg.get(key) or [])
    return cfg


async def get_config(db) -> dict:
    try:
        stored = await db.get_setting(SETTING_KEY)
    except Exception:
        logger.debug('Could not load lead config', exc_info=True)
        stored = None
    return normalize(stored if isinstance(stored, dict) else None)


async def save_config(db, partial: dict) -> dict:
    current = await get_config(db)
    merged = normalize(partial if isinstance(partial, dict) else {},
                         base=current)
    try:
        await db.set_setting(SETTING_KEY, merged)
    except Exception:
        logger.debug('Could not save lead config', exc_info=True)
    return merged


def _stage_of(lead: dict) -> int:
    if lead.get('deposit'):
        return 3
    if lead.get('joined'):
        return 2
    if lead.get('dm_nudged') or lead.get('touched'):
        return 1
    return 0


def snapshot(lead: dict | None, cfg: dict | None = None) -> dict:
    lead = lead if isinstance(lead, dict) else {}
    cfg = cfg or DEFAULT_CONFIG
    stage = _stage_of(lead)
    label = ''
    if stage >= 3:
        label = str(cfg.get('deposit_label') or 'Deposit done')
    elif stage == 2:
        label = str(cfg.get('joined_label') or 'Joined')
    elif stage == 1:
        label = 'Engaged'
    return {
        'stage': stage,
        'joined': bool(lead.get('joined')),
        'deposit': bool(lead.get('deposit')),
        'dm_nudged': bool(lead.get('dm_nudged')),
        'contained': bool(lead.get('contained')),
        'label': label,
    }


def _matches(text: str, phrases) -> bool:
    lowered = (text or '').casefold()
    for phrase in phrases or []:
        needle = str(phrase or '').strip().casefold()
        if not needle:
            continue
        if re.search(r'(?<!\w)' + re.escape(needle) + r'(?!\w)', lowered):
            return True
    return False


async def _load_lead(db, user_id: int) -> dict:
    try:
        doc = await db.collection('users').find_one(
            {'_id': int(user_id)}, {'lead': 1})
    except Exception:
        logger.debug('Could not load lead for user %s', user_id,
                     exc_info=True)
        return {}
    lead = (doc or {}).get('lead')
    return dict(lead) if isinstance(lead, dict) else {}


async def _save_lead(db, user_id: int, lead: dict) -> None:
    lead = dict(lead)
    lead['stage'] = _stage_of(lead)
    lead['updated_at'] = datetime.now(timezone.utc).isoformat()
    await db.collection('users').update_one(
        {'_id': int(user_id)}, {'$set': {'lead': lead}}, upsert=True)


async def record_message(db, user_id: int, text: str,
                         cfg: dict | None = None) -> dict | None:
    '''Detect joined/deposit phrases in one user message and persist
    the ladder. Returns the snapshot, or None when leads are off.'''
    if not user_id or int(user_id) <= 0:
        return None
    cfg = cfg if cfg is not None else await get_config(db)
    if not cfg.get('enabled'):
        return None
    lead = await _load_lead(db, int(user_id))
    lead['touched'] = True
    if text:
        if not lead.get('joined') and _matches(
                text, cfg.get('joined_patterns')):
            lead['joined'] = True
        if not lead.get('deposit') and _matches(
                text, cfg.get('deposit_patterns')):
            lead['deposit'] = True
    await _save_lead(db, int(user_id), lead)
    return snapshot(lead, cfg)


async def set_flag(db, user_id: int, flag: str, value: bool = True,
                   cfg: dict | None = None) -> dict | None:
    if flag not in FLAGS or not user_id or int(user_id) <= 0:
        return None
    cfg = cfg if cfg is not None else await get_config(db)
    if not cfg.get('enabled'):
        return None
    lead = await _load_lead(db, int(user_id))
    lead[flag] = bool(value)
    lead['touched'] = True
    await _save_lead(db, int(user_id), lead)
    return snapshot(lead, cfg)


async def prompt_line(db, user_id: int, cfg: dict | None = None) -> str:
    '''One system-prompt line carrying the ladder into every turn, so
    the model never re-asks a completed rung. Empty when leads are
    off or nothing is known about this user yet.'''
    if not user_id or int(user_id) <= 0:
        return ''
    cfg = cfg if cfg is not None else await get_config(db)
    if not cfg.get('enabled'):
        return ''
    lead = await _load_lead(db, int(user_id))
    if not lead:
        return ''
    snap = snapshot(lead, cfg)
    template = str(cfg.get('prompt_template') or '')
    if not template:
        return ''
    contained_note = str(cfg.get('contained_note') or '') \
        if snap['contained'] else ''
    try:
        return template.replace('{stage}', str(snap['stage'])) \
            .replace('{joined}', 'yes' if snap['joined'] else 'no') \
            .replace('{deposit}', 'yes' if snap['deposit'] else 'no') \
            .replace('{contained_note}', contained_note).strip()
    except Exception:
        logger.debug('Lead prompt template render failed', exc_info=True)
        return ''
