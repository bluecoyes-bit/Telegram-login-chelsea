'''
Quick Replies: operator-approved instant answers for repeated questions.

Design (future-proof on purpose):
- Content lives in MongoDB (``quick_replies`` collection) — never in code.
  Each entry has trigger phrases, several answer *variants*, an approval
  status (draft suggestions never go live until approved), an enabled
  flag and a priority for tie-breaking.
- Matching is layered and forgiving: exact phrase, substring, then
  token-overlap (Jaccard) fuzzy matching on normalized text, so
  Hinglish phrasing variations still hit.
- Human feel comes from rotation, not repetition: the variant is picked
  at random but never the same one twice in a row for the same user,
  answers are personalized ({first_name}/{username}/...), and a
  per-user cooldown lets the AI take over if the same quick reply would
  fire again too soon.
- Suggestions are mined from real chat history: frequently asked
  questions whose actual past assistant answers become the draft
  variants. Nothing suggested is live until the operator approves it,
  so no fabricated facts can ship.
'''

from __future__ import annotations

import re
import secrets
from datetime import datetime, timedelta, timezone

from sirchatalot.logging_setup import get_logger

logger = get_logger('quick_replies')

COLLECTION = 'quick_replies'
USAGE_COLLECTION = 'quick_reply_usage'
MATCH_THRESHOLD = 60
COOLDOWN_SECONDS = 600
SUGGEST_MIN_COUNT = 3
SUGGEST_LIMIT = 10

_STOPWORDS = {
    'the', 'a', 'an', 'is', 'are', 'was', 'were', 'be', 'been', 'what',
    'when', 'where', 'which', 'who', 'whom', 'why', 'how', 'please',
    'tell', 'me', 'us', 'to', 'of', 'for', 'in', 'on', 'at', 'do', 'does',
    'did', 'can', 'could', 'will', 'would', 'should', 'i', 'you', 'we',
    'it', 'this', 'that', 'these', 'those', 'my', 'your', 'our', 'and',
    'or', 'if', 'kya', 'hai', 'hain', 'ka', 'ki', 'ke', 'ko', 'se', 'me',
    'mein', 'bhai', 'sir', 'ji', 'pls', 'plz', 'ok', 'okay', 'hello',
    'hi', 'hey', 'namaste', 'yo',
}
_PUNCT_RE = re.compile(r'[^\w\s]', flags=re.UNICODE)
_WS_RE = re.compile(r'\s+')


def normalize(text: str) -> str:
    text = _PUNCT_RE.sub(' ', str(text or '').casefold())
    return _WS_RE.sub(' ', text).strip()


def tokens(text: str) -> set:
    return {t for t in normalize(text).split()
            if len(t) > 1 and t not in _STOPWORDS}


def score_match(message: str, triggers) -> int:
    '''Best match score (0-100) of a user message against trigger phrases.'''
    norm_msg = normalize(message)
    if not norm_msg:
        return 0
    msg_tokens = tokens(message)
    best = 0
    for trigger in triggers or []:
        norm_trig = normalize(trigger)
        if not norm_trig:
            continue
        if norm_msg == norm_trig:
            return 100
        if norm_trig in norm_msg:
            best = max(best, 85)
            continue
        if len(norm_msg) >= 8 and norm_msg in norm_trig:
            best = max(best, 70)
            continue
        trig_tokens = tokens(trigger)
        if msg_tokens and trig_tokens:
            inter = len(msg_tokens & trig_tokens)
            union = len(msg_tokens | trig_tokens)
            if union and inter / union >= 0.6:
                best = max(best, 50 + int(40 * inter / union))
    return best


def clean_lines(value) -> list:
    '''Accept a list or newline/comma text; return cleaned unique lines.'''
    if isinstance(value, str):
        parts = [p.strip() for p in re.split(r'[\n,]+', value)]
    elif isinstance(value, (list, tuple)):
        parts = [str(v).strip() for v in value]
    else:
        parts = []
    out, seen = [], set()
    for part in parts:
        key = part.casefold()
        if part and key not in seen:
            seen.add(key)
            out.append(part[:500])
    return out[:20]


async def find_entry(db, text: str):
    '''Best approved+enabled entry for this message, or None.'''
    best_entry, best_key = None, None
    async for doc in db.collection(COLLECTION).find(
            {'status': 'approved', 'enabled': True}):
        score = score_match(text, doc.get('triggers') or [])
        if score < MATCH_THRESHOLD:
            continue
        key = (score, int(doc.get('priority') or 0))
        if best_key is None or key > best_key:
            best_entry, best_key = doc, key
    return best_entry


def _pick_variant(variants: list, last_idx) -> int:
    if len(variants) <= 1:
        return 0
    choices = [i for i in range(len(variants)) if i != last_idx]
    return secrets.choice(choices)


async def match_reply(db, text: str, *, user_id) -> str | None:
    '''Instant personalised answer for a repeated question, or None to
    fall through to the normal AI pipeline. Rotates variants, honours a
    per-user cooldown, and records usage.'''
    entry = await find_entry(db, text)
    if entry is None:
        return None
    variants = [v for v in (entry.get('variants') or []) if str(v).strip()]
    if not variants:
        return None
    usage_id = f'{entry.get("_id")}:{user_id}'
    usage = await db.collection(USAGE_COLLECTION).find_one({'_id': usage_id}) \
        or {}
    last_used = usage.get('last_used_at')
    if last_used is not None:
        if isinstance(last_used, str):
            try:
                last_used = datetime.fromisoformat(last_used)
            except ValueError:
                last_used = None
        if last_used is not None:
            if last_used.tzinfo is None:
                last_used = last_used.replace(tzinfo=timezone.utc)
            if datetime.now(timezone.utc) - last_used \
                    < timedelta(seconds=COOLDOWN_SECONDS):
                return None
    idx = _pick_variant(variants, usage.get('last_variant_idx'))
    now = datetime.now(timezone.utc)
    await db.collection(USAGE_COLLECTION).update_one(
        {'_id': usage_id},
        {'$set': {'entry_id': str(entry.get('_id')), 'user_id': int(user_id),
                  'last_variant_idx': idx, 'last_used_at': now},
         '$inc': {'uses': 1}},
        upsert=True)
    await db.collection(COLLECTION).update_one(
        {'_id': entry.get('_id')},
        {'$set': {'last_used_at': now}, '$inc': {'usage_count': 1}})
    try:
        full_name, username = await db.get_user_identity(int(user_id))
    except Exception:
        full_name, username = None, None
    parts = str(full_name or '').split(' ', 1)
    # Fallback keeps templates grammatical for users without a stored
    # name (e.g. dashboard sessions): "Bilkul, dost! ..." not "Bilkul, !"
    first = parts[0] if parts and parts[0] else 'dost'
    last = parts[1] if len(parts) > 1 else ''
    rendered = variants[idx]
    for token, value in (
            ('{first_name}', first),
            ('{last_name}', last),
            ('{username}', f'@{username}' if username else ''),
            ('{mention}', f'@{username}' if username else (first or 'there'))):
        rendered = rendered.replace(token, value)
    return rendered


def _message_text(msg) -> str:
    content = (msg or {}).get('content')
    if isinstance(content, str):
        return content.strip()
    if isinstance(content, list):
        parts = []
        for part in content:
            if isinstance(part, dict) and part.get('type') in (None, 'text'):
                parts.append(str(part.get('text') or ''))
        return ''.join(parts).strip()
    return str((msg or {}).get('text') or '').strip()


def _clean_question(raw: str) -> str:
    text = re.sub(r'^\[Replying to[^\]]*\]\s*', '', raw or '').strip()
    text = text.replace('[image]', '').strip()
    text = re.sub(r'\s+', ' ', text)
    return text


def _clean_answer(raw: str) -> str:
    text = _clean_question(raw)
    # Drop dashboard-only Sources footers from harvested answers.
    text = re.split(r'\n\s*\*Sources:\*', text)[0].strip()
    return text


async def suggest_from_history(db, *, min_count: int = SUGGEST_MIN_COUNT,
                               limit: int = SUGGEST_LIMIT) -> list:
    '''Mine chat history for frequently asked questions and create draft
    quick replies seeded from the actual past assistant answers.
    Returns the created draft documents.'''
    pairs = []  # (raw question, raw answer)
    async for doc in db.collection('chat_history').find({}):
        messages = doc.get('messages') or []
        for i, msg in enumerate(messages):
            if msg.get('role') != 'user':
                continue
            question = _clean_question(_message_text(msg))
            if len(question) < 8 or question.startswith('/'):
                continue
            answer = ''
            for nxt in messages[i + 1:]:
                if nxt.get('role') == 'assistant':
                    answer = _clean_answer(_message_text(nxt))
                    break
                if nxt.get('role') == 'user':
                    break
            if 10 <= len(answer) <= 800:
                pairs.append((question, answer))
    if not pairs:
        return []
    # Cluster by token-set similarity (greedy, most frequent first).
    counts: dict = {}
    answers_by_norm: dict = {}
    for question, answer in pairs:
        key = normalize(question)
        if not key:
            continue
        counts[key] = counts.get(key, 0) + 1
        answers_by_norm.setdefault(key, []).append((question, answer))
    ordered = sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))
    clusters = []
    for norm_q, count in ordered:
        placed = False
        for cluster in clusters:
            a, b = tokens(norm_q), tokens(cluster['rep'])
            if a and b:
                j = len(a & b) / len(a | b)
                if j >= 0.6:
                    cluster['keys'].append(norm_q)
                    cluster['count'] += count
                    placed = True
                    break
        if not placed:
            clusters.append({'rep': norm_q, 'keys': [norm_q], 'count': count})
    clusters.sort(key=lambda c: -c['count'])

    existing = [doc async for doc in db.collection(COLLECTION).find({})]
    covered_norms = set()
    for doc in existing:
        for trig in doc.get('triggers') or []:
            covered_norms.add(normalize(trig))
    created = []
    now = datetime.now(timezone.utc)
    for cluster in clusters:
        if cluster['count'] < min_count or len(created) >= limit:
            continue
        # Already covered by an approved entry (or an existing draft)?
        covered = any(normalize(k) in covered_norms for k in cluster['keys'])
        if not covered:
            for doc in existing:
                if score_match(cluster['rep'],
                               doc.get('triggers') or []) >= MATCH_THRESHOLD:
                    covered = True
                    break
        if covered:
            continue
        phrasings: dict = {}
        answers: dict = {}
        for key in cluster['keys']:
            for raw_q, raw_a in answers_by_norm.get(key, []):
                phrasings[raw_q] = phrasings.get(raw_q, 0) + 1
                answers[raw_a] = answers.get(raw_a, 0) + 1
        triggers = [q for q, _ in sorted(
            phrasings.items(), key=lambda kv: -kv[1])][:3]
        variants = [a for a, _ in sorted(
            answers.items(), key=lambda kv: (len(kv[0]), -kv[1]))][:3]
        if not triggers or not variants:
            continue
        doc = {'_id': secrets.token_hex(8),
               'triggers': triggers, 'variants': variants,
               'category': '', 'enabled': True, 'status': 'draft',
               'priority': 0, 'usage_count': 0, 'last_used_at': None,
               'created_from': 'suggestion', 'source_count': cluster['count'],
               'created_at': now, 'updated_at': now}
        await db.collection(COLLECTION).insert_one(doc)
        created.append(doc)
        existing.append(doc)
        for trig in triggers:
            covered_norms.add(normalize(trig))
        logger.info('Quick reply suggestion drafted for %r (%s asks)',
                    triggers[0][:60], cluster['count'])
    return created
