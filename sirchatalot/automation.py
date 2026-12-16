'''
Operator automation settings for agent tools.

Everything here is dashboard-controlled (Behaviour → Automation &
Agent tools) so nothing about calculators, deterministic routing,
chat-teaching or tool approvals is hardcoded behaviour:

- calculator_enabled: the safe-math calculator tool is offered.
- deterministic_enabled: pure arithmetic messages and image-phrase
  messages are answered straight by their tool, without a model turn.
- deterministic_image_phrases: configurable message prefixes that
  trigger the direct image path (one per line in the UI).
- teach_enabled / teach_phrases: natural-language teaching in chat
  ("yaad rakho ke ...") — an admin message starting with one of
  these phrases becomes a confirm-before-save lesson proposal.
- approval_tools: tools that must be approved (Telegram inline
  Approve/Deny, or the dashboard approve endpoint) before they run.
'''

from sirchatalot.logging_setup import get_logger

logger = get_logger('automation')

SETTING_KEY = 'automation_config'

ALL_TOOLS = ('calculator', 'generate_image', 'broadcast_groups',
             'schedule_message', 'set_group_welcome')
APPROVABLE_TOOLS = ('generate_image', 'broadcast_groups',
                    'schedule_message', 'set_group_welcome')

DEFAULT_CONFIG = {
    'calculator_enabled': True,
    'deterministic_enabled': True,
    'language_notice_enabled': True,
    'deterministic_image_phrases': [
        'imagine', 'image banao', 'tasveer banao', 'photo banao',
        'picture banao', 'image bana do',
    ],
    'teach_enabled': True,
    'teach_phrases': [
        'yaad rakho', 'remember that', 'note karo', 'seekho ke',
        'learn that', 'dhyaan do ke',
    ],
    'approval_tools': ['broadcast_groups', 'schedule_message',
                       'set_group_welcome'],
}


def _clean_phrases(value, fallback):
    if not isinstance(value, list):
        return list(fallback)
    out = []
    for item in value:
        text = str(item or '').strip()
        if text and text not in out:
            out.append(text[:80])
    return out


def normalize(partial: dict | None, base: dict | None = None) -> dict:
    cfg = dict(base or DEFAULT_CONFIG)
    if not isinstance(partial, dict):
        return cfg
    for key in ('calculator_enabled', 'deterministic_enabled',
                'teach_enabled', 'language_notice_enabled'):
        if key in partial:
            cfg[key] = bool(partial[key])
    for key in ('deterministic_image_phrases', 'teach_phrases'):
        if key in partial:
            cfg[key] = _clean_phrases(partial[key], cfg.get(key) or [])
    if 'approval_tools' in partial:
        wanted = partial.get('approval_tools') or []
        cfg['approval_tools'] = [
            str(t) for t in wanted if str(t) in APPROVABLE_TOOLS]
    return cfg


async def get_config(db) -> dict:
    try:
        stored = await db.get_setting(SETTING_KEY)
    except Exception:
        logger.debug('Could not load automation config', exc_info=True)
        stored = None
    return normalize(stored if isinstance(stored, dict) else None)


async def save_config(db, partial: dict) -> dict:
    current = await get_config(db)
    merged = normalize(partial if isinstance(partial, dict) else {}, base=current)
    try:
        await db.set_setting(SETTING_KEY, merged)
    except Exception:
        logger.debug('Could not save automation config', exc_info=True)
    return merged


def extract_teach(text: str, cfg: dict) -> str | None:
    '''If the message starts with a configured teach phrase, return the
    lesson text after it; otherwise None. Pure and easily testable.'''
    if not cfg or not cfg.get('teach_enabled'):
        return None
    cleaned = ' '.join(str(text or '').split())
    if not cleaned:
        return None
    lowered = cleaned.casefold()
    for phrase in cfg.get('teach_phrases') or []:
        needle = str(phrase or '').strip().casefold()
        if not needle:
            continue
        if lowered == needle or lowered.startswith(needle + ' '):
            lesson = cleaned[len(needle):].strip(' :,-')
            return lesson[:1000] or None
    return None
