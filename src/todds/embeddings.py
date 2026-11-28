"""Embedding backends.

Default: OpenAI ``text-embedding-3-large`` truncated to ``dimensions=512``.
A local sentence-transformers backend is provided as an API-free fallback
(useful for tests / CI).
"""

from __future__ import annotations

import time
from typing import Protocol, Sequence, runtime_checkable

import numpy as np


@runtime_checkable
class Embedder(Protocol):
    def encode(self, texts: Sequence[str], **kwargs) -> np.ndarray: ...


def _normalize(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float32)
    norms = np.linalg.norm(x, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return x / norms


class OpenAIEmbedding:
    """OpenAI embeddings with batching, exponential-backoff retry and L2 norm.

    ``model`` defaults to ``text-embedding-3-large`` and ``dimensions`` to 512
    (supported natively by the v3 models, cheaper than the full 3072 dims).
    """

    def __init__(
        self,
        model: str = "text-embedding-3-large",
        dimensions: int = 512,
        api_key: str | None = None,
        base_url: str | None = None,
        batch_size: int = 256,
        max_retries: int = 6,
        timeout: float = 120.0,
        max_input_tokens: int = 8000,
    ):
        from openai import OpenAI

        kwargs = {}
        if api_key is not None:
            kwargs["api_key"] = api_key
        if base_url is not None:
            kwargs["base_url"] = base_url
        self.client = OpenAI(timeout=timeout, max_retries=0, **kwargs)
        self.model = model
        self.dimensions = dimensions
        self.batch_size = batch_size
        self.max_retries = max_retries
        self.max_input_tokens = max_input_tokens
        self.total_tokens = 0  # cumulative API usage, for cost reporting

    def _truncate(self, text: str) -> str:
        """Clamp to max_input_tokens (models cap at 8192); char fallback if no tiktoken."""
        enc = self._encoder()
        if enc is not None:
            ids = enc.encode_ordinary(text)
            if len(ids) > self.max_input_tokens:
                text = enc.decode(ids[: self.max_input_tokens])
        elif len(text) > self.max_input_tokens * 4:
            text = text[: self.max_input_tokens * 4]
        return text

    def _encoder(self):
        if not hasattr(self, "_enc"):
            try:
                import tiktoken
                self._enc = tiktoken.get_encoding("cl100k_base")
            except ImportError:
                self._enc = None
        return self._enc

    def encode(self, texts: Sequence[str], show_progress: bool = False, **_) -> np.ndarray:
        texts = [self._truncate(t.replace("\n", " ") if t.strip() else " ")
                 for t in texts]
        out: list[list[float]] = []
        for start in range(0, len(texts), self.batch_size):
            batch = texts[start:start + self.batch_size]
            out.extend(self._embed_batch(batch))
            if show_progress:
                print(f"  embeddings: {min(start + self.batch_size, len(texts))}/{len(texts)}", flush=True)
        return _normalize(np.array(out, dtype=np.float32))

    def _embed_batch(self, batch: list[str]) -> list[list[float]]:
        import openai

        delay = 1.0
        for attempt in range(self.max_retries):
            try:
                resp = self.client.embeddings.create(
                    model=self.model, input=batch, dimensions=self.dimensions
                )
                resp.data.sort(key=lambda d: d.index)
                self.total_tokens += getattr(resp.usage, "total_tokens", 0)
                return [d.embedding for d in resp.data]
            except (openai.RateLimitError, openai.APIConnectionError,
                    openai.APITimeoutError, openai.InternalServerError) as e:
                if attempt == self.max_retries - 1:
                    raise
                time.sleep(delay)
                delay *= 2
        raise RuntimeError("unreachable")


class SentenceTransformerEmbedding:
    """Local fallback (no API key needed), e.g. ``all-MiniLM-L6-v2``."""

    def __init__(self, model: str = "all-MiniLM-L6-v2", device: str | None = None):
        from sentence_transformers import SentenceTransformer

        self.model = SentenceTransformer(model, device=device)

    def encode(self, texts: Sequence[str], show_progress: bool = False, **_) -> np.ndarray:
        emb = self.model.encode(
            list(texts), show_progress_bar=show_progress, convert_to_numpy=True
        )
        return _normalize(emb)


class HashEmbedding:
    """Deterministic hashing embedder for tests (no network, no model)."""

    def __init__(self, dimensions: int = 512, seed: int = 0):
        self.dimensions = dimensions
        self.seed = seed

    def encode(self, texts: Sequence[str], **_) -> np.ndarray:
        import re
        import zlib

        def h(x: str) -> int:   # stable across processes (unlike the built-in hash)
            return zlib.crc32(x.encode("utf-8")) + self.seed
        out = np.zeros((len(texts), self.dimensions), dtype=np.float32)
        for i, t in enumerate(texts):
            # small per-document noise ...
            r = np.random.default_rng(h(t))
            out[i] = 0.05 * r.standard_normal(self.dimensions)
            # ... plus a strong bag-of-words signal so similar texts are close
            for w in set(re.findall(r"[a-z0-9]+", t.lower())):
                r = np.random.default_rng(h(w))
                out[i] += r.standard_normal(self.dimensions)
        return _normalize(out)


class CachedEmbedding:
    """Memoizing wrapper: each distinct string is encoded once (keyword strings are
    re-encoded across pipeline stages; with a paid API this also saves tokens)."""

    def __init__(self, base: Embedder):
        self.base = base.base if isinstance(base, CachedEmbedding) else base
        self._cache: dict[str, np.ndarray] = {}

    def encode(self, texts: Sequence[str], **kwargs) -> np.ndarray:
        texts = list(texts)
        missing = [t for t in dict.fromkeys(texts) if t not in self._cache]
        if missing:
            E = np.asarray(self.base.encode(missing, **kwargs), dtype=np.float32)
            self._cache.update(zip(missing, E))
        if not texts:
            return np.zeros((0, 0), dtype=np.float32)
        return np.stack([self._cache[t] for t in texts])

    @property
    def total_tokens(self) -> int:
        return getattr(self.base, "total_tokens", 0)


def make_embedder(spec: str | Embedder = "openai:text-embedding-3-large:512",
                  dimensions: int = 512) -> Embedder:
    """Build an embedder from a spec string or pass through an instance.

    Specs: ``openai:<model>[:dims]`` (default dims 512), ``st:<model>``, ``hash:<dims>``.
    """
    if not isinstance(spec, str):
        return spec
    if spec.startswith("openai:"):
        parts = spec.split(":")
        model = parts[1] if len(parts) > 1 else "text-embedding-3-large"
        dims = int(parts[2]) if len(parts) > 2 else dimensions
        return OpenAIEmbedding(model=model, dimensions=dims)
    if spec.startswith("st:"):
        return SentenceTransformerEmbedding(model=spec[3:])
    if spec.startswith("hash:"):
        return HashEmbedding(dimensions=int(spec[5:]))
    if spec == "hash":
        return HashEmbedding(dimensions=dimensions)
    raise ValueError(f"unknown embedder spec: {spec!r}")
