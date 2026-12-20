'''Embeddings engines: OpenAI-compatible API or fully local ONNX (ChromaDB's
bundled MiniLM model — no API calls, model is downloaded on first use).'''

import asyncio
import os
import time

from openai import AsyncOpenAI

from sirchatalot.config import EmbeddingsConfig
from sirchatalot.logging_setup import get_logger

logger = get_logger('embeddings')


class EmbeddingsEngine:
    def __init__(self, cfg: EmbeddingsConfig, proxy: str | None = None):
        self.cfg = cfg
        from sirchatalot.engine import openai_http_client
        self.client = AsyncOpenAI(api_key=cfg.api_key, base_url=cfg.base_url,
                                  http_client=openai_http_client(proxy))

    async def get_embeddings(self, texts: list[str]) -> list[list[float]]:
        '''Embeddings for a list of texts. Raises on failure.'''
        response = await self.client.embeddings.create(model=self.cfg.model, input=texts)
        return [item.embedding for item in response.data]

    async def get_embedding(self, text: str) -> list[float]:
        return (await self.get_embeddings([text]))[0]


class LocalEmbeddings:
    '''all-MiniLM-L6-v2 via ONNX runtime, bundled with ChromaDB.

    Import/load lazily so booting never fails when chromadb or the model
    download is unavailable; RAG then falls back to lexical retrieval.
    A failed load is backed off briefly instead of being retried on every
    query.'''

    LOAD_TIMEOUT = 60.0
    FAILURE_COOLDOWN = 600.0

    def __init__(self):
        self._fn = None
        self._failed_until = 0.0

    def _engine(self):
        if self._fn is None:
            from chromadb.utils.embedding_functions import ONNXMiniLM_L6_V2
            self._fn = ONNXMiniLM_L6_V2()
        return self._fn

    async def get_embeddings(self, texts: list[str]) -> list[list[float]]:
        if time.monotonic() < self._failed_until:
            raise RuntimeError('local embeddings are temporarily unavailable')

        def _run():
            return self._engine()(texts)

        try:
            vectors = await asyncio.wait_for(
                asyncio.to_thread(_run), timeout=self.LOAD_TIMEOUT)
        except Exception:
            self._failed_until = time.monotonic() + self.FAILURE_COOLDOWN
            raise
        return [list(map(float, v)) for v in vectors]

    async def get_embedding(self, text: str) -> list[float]:
        return (await self.get_embeddings([text]))[0]


class _DisabledEmbeddings:
    '''Lexical-fallback embeddings: retrieval uses lexical search instead
    of vectors. Used on Render (ephemeral disk): the ONNX model is a
    79MB download on every boot and the free 0.15-CPU instance cannot
    run it anyway — lexical retrieval already covers queries well.'''

    async def get_embeddings(self, texts: list[str]) -> list[list[float]]:
        raise RuntimeError('local embeddings disabled on this host')

    async def get_embedding(self, text: str) -> list[float]:
        raise RuntimeError('local embeddings disabled on this host')


def _local_embeddings_disabled() -> bool:
    return (os.environ.get('SIRCHATALOT_DISABLE_LOCAL_EMBEDDINGS') in ('1', 'true')
            or 'RENDER' in os.environ)


def make_embeddings_engine(cfg: EmbeddingsConfig, proxy: str | None = None):
    if cfg.provider == 'local':
        if _local_embeddings_disabled():
            logger.info('Local ONNX embeddings disabled (Render/ephemeral host) — '
                        'lexical retrieval')
            return _DisabledEmbeddings()
        logger.info('Using local ONNX embeddings (all-MiniLM-L6-v2)')
        return LocalEmbeddings()
    return EmbeddingsEngine(cfg, proxy=proxy)
