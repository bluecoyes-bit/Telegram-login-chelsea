'''
Model registry: per-user model selection and the fallback chain.
'''

from sirchatalot.config import AppConfig
from sirchatalot.db import Database
from sirchatalot.engine import RETRIABLE_ERRORS, ChatResult, LLMEngine, sanitize_for
from sirchatalot.logging_setup import get_logger

logger = get_logger('registry')

# A vision-capable model can still be served by a backend that rejects
# image parts (e.g. llama.cpp started without --mmproj). The server says
# so explicitly; treat that as "this engine has no working vision"
# instead of failing every turn whose history contains an old photo.
_IMAGE_UNSUPPORTED_HINTS = ('image input is not supported',
                            'image input not supported',
                            'images are not supported',
                            'does not support image',
                            'no image input')


def _is_image_unsupported(error: Exception) -> bool:
    text = str(error).casefold()
    return any(hint in text for hint in _IMAGE_UNSUPPORTED_HINTS)


class AllModelsFailedError(Exception):
    def __init__(self, chain: list[str], last_error: Exception | None):
        super().__init__(f'All models failed ({" -> ".join(chain)}): {last_error}')
        self.chain = chain
        self.last_error = last_error


class ModelRegistry:
    def __init__(self, cfg: AppConfig, db: Database):
        self.engines = {spec.name: LLMEngine(spec, default_proxy=cfg.proxies.llm)
                        for spec in cfg.models}
        self.default = cfg.default_model
        self.fallback_chain = cfg.fallback_chain
        self.db = db
        # Engines whose server rejected image input at runtime. Kept in
        # memory only (never persisted): a server restarted with
        # --mmproj regains real vision on the next process start.
        self._visionless: set[str] = set()
        # Optional async hook (wired in build_services) invoked once per
        # engine when its server first rejects image input. It flips
        # the live spec's vision off and persists vision=false in the
        # dashboard overrides, so the dashboard Vision toggle turns
        # itself OFF and stays off across restarts.
        self.on_vision_unsupported = None

    def engine(self, name: str) -> LLMEngine:
        # a model removed from the config silently reverts the user to the default
        return self.engines.get(name) or self.engines[self.default]

    async def engine_for_user(self, user_id: int) -> LLMEngine:
        name = await self.db.get_selected_model(user_id)
        return self.engine(name) if name else self.engines[self.default]

    async def spec_for_user(self, user_id: int):
        return (await self.engine_for_user(user_id)).spec

    async def select(self, user_id: int, name: str) -> bool:
        if name not in self.engines:
            return False
        await self.db.set_selected_model(user_id, name)
        return True

    async def complete(self, user_id: int, messages: list, tools: list | None = None,
                       tool_choice: str | None = None, end_user: str | None = None,
                       primary: LLMEngine | None = None,
                       max_tokens: int | None = None,
                       temperature: float | None = None,
                       stop: list | None = None):
        '''
        Complete with the user's model, falling back along fallback_chain on
        retriable API errors. Returns (ChatResult, spec actually used).
        Pass `primary` when the caller already resolved the user's engine
        (avoids a DB read per call in the agent loop).
        '''
        if primary is None:
            primary = await self.engine_for_user(user_id)
        chain = [primary.spec.name] + [n for n in self.fallback_chain if n != primary.spec.name]
        last_error = None
        for name in chain:
            eng = self.engines[name]
            spec = eng.spec
            if name in self._visionless and spec.vision:
                # This server already rejected image input once; never
                # send it photos again this process lifetime.
                spec = spec.model_copy(update={'vision': False})
            msgs = sanitize_for(messages, spec)
            t = tools if (tools and spec.tools) else None
            extra = {}
            if max_tokens is not None:
                extra['max_tokens'] = max_tokens
            if temperature is not None:
                extra['temperature'] = temperature
            if stop:
                extra['stop'] = stop
            try:
                result = await eng.complete(msgs, tools=t, tool_choice=tool_choice if t else None,
                                            end_user=end_user, **extra)
            except RETRIABLE_ERRORS as e:
                if _is_image_unsupported(e) and spec.vision:
                    # Declared vision-capable but the server refuses
                    # images (e.g. llama.cpp without --mmproj). Remember
                    # it, then retry the SAME engine once with the
                    # history flattened to text — an old photo in
                    # history must never poison every later text turn.
                    first_detection = name not in self._visionless
                    self._visionless.add(name)
                    if first_detection and self.on_vision_unsupported:
                        try:
                            await self.on_vision_unsupported(name)
                        except Exception:
                            logger.debug(
                                'Auto vision-off persistence failed for %s',
                                name, exc_info=True)
                    logger.warning(
                        f'Model {name} rejected image input for user '
                        f'{user_id}; retrying text-only: {e}')
                    text_spec = spec.model_copy(update={'vision': False})
                    text_msgs = sanitize_for(messages, text_spec)
                    try:
                        result = await eng.complete(
                            text_msgs, tools=t,
                            tool_choice=tool_choice if t else None,
                            end_user=end_user, **extra)
                        if name != chain[0]:
                            logger.warning(f'Fell back from {chain[0]} to {name} for user {user_id}')
                        return result, spec
                    except RETRIABLE_ERRORS as retry_error:
                        last_error = retry_error
                        logger.warning(f'Model {name} failed for user {user_id}, trying next: {retry_error}')
                        continue
                last_error = e
                logger.warning(f'Model {name} failed for user {user_id}, trying next: {e}')
                continue
            if name != chain[0]:
                logger.warning(f'Fell back from {chain[0]} to {name} for user {user_id}')
            return result, spec
        raise AllModelsFailedError(chain, last_error)


def summary_engine(registry: ModelRegistry) -> LLMEngine:
    '''Engine used for auxiliary calls (summaries, moderation): the default model.'''
    return registry.engines[registry.default]
