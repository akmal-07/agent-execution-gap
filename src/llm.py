"""Shared transport for OpenAI-compatible chat-completions and embeddings endpoints."""

from hashlib import sha256
import json
from math import isfinite
import os
from pathlib import Path
import re
import tempfile
import time
from urllib.error import HTTPError, URLError
from urllib.request import HTTPRedirectHandler, Request, build_opener

CONFIG = Path(__file__).resolve().parents[1] / "config.yaml"
DEFAULT_BASE_URL = "https://api.openai.com/v1"
DEFAULT_EMBEDDING_CACHE = Path(".cache") / "embeddings.json"
# Waits before retries 2 and 3. Only rate limits, 5xx and transport failures retry.
RETRY_DELAYS_S = (2.0, 8.0, 20.0, 45.0)
EMBEDDING_BATCH = 16
_sleep = time.sleep


class ModelError(RuntimeError):
    """Model configuration, transport, or response failure."""


class ModelReply(str):
    """The provider's raw assistant text, carrying call metadata for the results row."""

    def __new__(cls, text, meta):
        reply = super().__new__(cls, text)
        reply.meta = meta
        return reply


class Embeddings(list):
    """Embedding vectors in input order, carrying the embedding model name."""

    def __init__(self, vectors, model):
        super().__init__(vectors)
        self.model = model


class _NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        # Keep the credential scoped to the configured endpoint.
        return None


def _config_value(key):
    # The preregistration config uses flat, unquoted scalars.
    match = re.search(rf"^{key}:[ \t]*([^#\r\n]+)", CONFIG.read_text(encoding="utf-8"), re.M)
    return match[1].strip() if match else ""


def _settings():
    try:
        temperature = float(_config_value("temperature"))
    except ValueError:
        raise ModelError("config.yaml must set temperature: 0") from None
    if temperature != 0:
        raise ModelError("config.yaml temperature must be 0")
    configured = _config_value("model")
    override = os.getenv("OPENAI_MODEL", "").strip()
    if configured and configured.upper() != "TBD":
        if override and override != configured:
            raise ModelError("OPENAI_MODEL differs from the model fixed in config.yaml")
        return configured, configured, 0
    if not override:
        raise ModelError("OPENAI_MODEL is required until config.yaml names a model")
    return configured, override, 0


def _retryable(exc):
    if isinstance(exc, HTTPError):
        return exc.code == 429 or exc.code >= 500
    return isinstance(exc, (URLError, OSError))


_last_call_at = [0.0]


def _throttle():
    try:
        interval = float(os.getenv("OPENAI_MIN_INTERVAL_S", "0") or 0)
    except ValueError:
        interval = 0.0
    if interval > 0:
        wait = _last_call_at[0] + interval - time.monotonic()
        if wait > 0:
            _sleep(wait)
    _last_call_at[0] = time.monotonic()


def _retry_after(exc):
    headers = getattr(exc, "headers", None) or getattr(exc, "hdrs", None)
    value = headers.get("Retry-After") if headers else None
    try:
        return min(float(value), 120.0) if value else None
    except (TypeError, ValueError):
        return None


def _post_json(url, api_key, payload, what):
    """POST JSON with bounded retries. Errors never include the provider body or key."""
    data = json.dumps(payload).encode("utf-8")
    for attempt in range(1, len(RETRY_DELAYS_S) + 2):
        try:
            request = Request(
                url, data=data, method="POST",
                headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
            )
            _throttle()
            with build_opener(_NoRedirect()).open(request, timeout=60) as response:
                return json.load(response), attempt
        except (HTTPError, URLError, OSError) as exc:
            if isinstance(exc, HTTPError):
                exc.close()
            if not _retryable(exc) or attempt > len(RETRY_DELAYS_S):
                if isinstance(exc, HTTPError):
                    raise ModelError(f"Model endpoint returned HTTP {exc.code}") from None
                raise ModelError("Could not reach model endpoint") from None
            _sleep(_retry_after(exc) or RETRY_DELAYS_S[attempt - 1])
        except ValueError:
            raise ModelError(f"Invalid model endpoint or {what} response") from None


def call_model(messages):
    """Return the provider's raw assistant text for the harness to parse."""
    api_key = os.getenv("OPENAI_API_KEY", "").strip()
    if not api_key:
        raise ModelError("OPENAI_API_KEY is required")
    configured, model, temperature = _settings()
    base_url = os.getenv("OPENAI_BASE_URL", DEFAULT_BASE_URL).rstrip("/")
    payload = {"model": model, "messages": messages, "temperature": temperature}
    body, attempt = _post_json(f"{base_url}/chat/completions", api_key, payload,
                               "chat-completions")
    try:
        content = body["choices"][0]["message"]["content"]
    except (KeyError, IndexError, TypeError):
        raise ModelError("Invalid model endpoint or chat-completions response") from None
    if not isinstance(content, str):
        raise ModelError("Model response did not contain assistant text")
    served = body.get("model")
    usage = body.get("usage")
    return ModelReply(content, {
        "configured_model": configured,
        "requested_model": model,
        "served_model": served if isinstance(served, str) else None,
        "base_url": base_url,
        "temperature": temperature,
        "usage": usage if isinstance(usage, dict) else None,
        "attempts": attempt,
    })


# --- embeddings ------------------------------------------------------------------

def _vector(value):
    if (not isinstance(value, list) or not value
            or not all(isinstance(x, (int, float)) and not isinstance(x, bool) and isfinite(x)
                       for x in value)):
        raise ModelError("Embedding vectors must be non-empty lists of finite numbers")
    return [float(x) for x in value]


def _cache_path():
    return Path(os.getenv("OPENAI_EMBEDDING_CACHE", "").strip() or DEFAULT_EMBEDDING_CACHE)


def _load_cache(path):
    if not path.exists():
        return {}
    try:
        cache = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        raise ModelError(f"Unreadable embedding cache: {path}") from None
    if not isinstance(cache, dict) or not all(isinstance(v, dict) for v in cache.values()):
        raise ModelError(f"Invalid embedding cache: {path}")
    return cache


def _write_cache(path, cache):
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=path.name, suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(cache, f, sort_keys=True, allow_nan=False)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise


def _fetch_embeddings(texts, model):
    api_key = (os.getenv("OPENAI_EMBEDDING_API_KEY", "").strip()
               or os.getenv("OPENAI_API_KEY", "").strip())
    if not api_key:
        raise ModelError("OPENAI_EMBEDDING_API_KEY or OPENAI_API_KEY is required")
    base_url = (os.getenv("OPENAI_EMBEDDING_BASE_URL", "").strip()
                or os.getenv("OPENAI_BASE_URL", "").strip() or DEFAULT_BASE_URL).rstrip("/")
    body, _ = _post_json(f"{base_url}/embeddings", api_key, {"model": model, "input": texts},
                         "embeddings")
    data = body.get("data") if isinstance(body, dict) else None
    if not isinstance(data, list) or len(data) != len(texts):
        raise ModelError("Invalid model endpoint or embeddings response")
    try:
        items = sorted(enumerate(data), key=lambda pair: pair[1].get("index", pair[0]))
        indices = [item.get("index", i) for i, item in items]
        items = [item for _, item in items]
    except (KeyError, TypeError):
        raise ModelError("Invalid model endpoint or embeddings response") from None
    if indices != list(range(len(texts))) or any(isinstance(i, bool) for i in indices):
        raise ModelError("Embeddings response indices do not match the inputs")
    return [_vector(item.get("embedding")) for item in items]


def embed_texts(texts):
    """Embedding vectors for `texts`, in input order, via a disk cache.

    Cache entries are keyed by (embedding model, sha256(text)). Only cache misses
    are sent to the endpoint, so a fully cached call needs no key and no network.
    """
    texts = list(texts)
    if not all(isinstance(text, str) for text in texts):
        raise ModelError("embed_texts expects strings")
    model = os.getenv("OPENAI_EMBEDDING_MODEL", "").strip()
    if not model:
        raise ModelError("OPENAI_EMBEDDING_MODEL is required for embeddings")
    if not texts:
        return Embeddings([], model)
    path = _cache_path()
    cache = _load_cache(path)
    entries = cache.setdefault(model, {})
    keys = [sha256(text.encode("utf-8")).hexdigest() for text in texts]
    missing = list(dict.fromkeys(k for k in keys if k not in entries))
    if missing:
        by_key = dict(zip(keys, texts))
        for start in range(0, len(missing), EMBEDDING_BATCH):
            batch = missing[start:start + EMBEDDING_BATCH]
            fetched = _fetch_embeddings([by_key[k] for k in batch], model)
            known = {len(v) for v in entries.values()} | {len(v) for v in fetched}
            if len(known) != 1:  # checked before anything is cached
                raise ModelError("Embedding vectors have inconsistent dimensions")
            entries.update(zip(batch, fetched))
            _write_cache(path, cache)
    vectors = [_vector(entries[key]) for key in keys]
    if len({len(v) for v in vectors}) != 1:
        raise ModelError("Embedding vectors have inconsistent dimensions")
    return Embeddings(vectors, model)
