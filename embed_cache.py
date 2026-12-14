"""Shared Google GenAI client with disk-cached embeddings and rate-limit-safe generation."""

import hashlib
import json
import os
from pathlib import Path
import time
from typing import Callable


DEFAULT_EMBED_CACHE = Path(__file__).resolve().parent / ".cache" / "embeddings"
DEFAULT_CHAT_CACHE = Path(__file__).resolve().parent / ".cache" / "chat"


def load_local_env(env_path: Path | None = None) -> None:
    """Load key=value pairs from .env into os.environ without overwriting existing vars."""
    target = env_path or (Path(__file__).resolve().parent / ".env")
    if not target.is_file():
        return
    for raw_line in target.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        if line.startswith("export "):
            line = line[7:].strip()
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        if key:
            os.environ.setdefault(key, value)


def get_gemini_config() -> tuple[str, str, str]:
    """Return (api_key, embed_model, chat_model) from environment or .env."""
    load_local_env()
    api_key = os.getenv("GEMINI_API_KEY", "").strip().strip('"').strip("'")
    if not api_key or api_key in {"paste-your-gemini-key-here", "your-gemini-key-here"}:
        raise RuntimeError(
            "GEMINI_API_KEY is missing or still set to a placeholder. "
            "Set it in .env or PowerShell ($env:GEMINI_API_KEY='...')."
        )
    embed_model = os.getenv("GEMINI_EMBED_MODEL", "gemini-embedding-001").strip()
    chat_model = os.getenv("GEMINI_CHAT_MODEL", "gemini-3.5-flash-lite").strip()
    return api_key, embed_model, chat_model


def get_gemini_client():
    """Return (genai.Client, embed_model, chat_model)."""
    from google import genai

    api_key, embed_model, chat_model = get_gemini_config()
    return genai.Client(api_key=api_key), embed_model, chat_model


def is_rate_limit_error(exc: Exception) -> bool:
    """Return True if exc or its cause represents an HTTP 429 rate-limit error."""
    for err in (exc, exc.__cause__):
        if err is not None and ("429" in str(err) or "ratelimit" in type(err).__name__.lower()):
            return True
    return False


def call_with_rate_limit_retry(fn: Callable):
    """Execute fn() with exponential backoff on HTTP 429 rate-limit errors."""
    backoff = (15, 30, 60)
    for attempt in range(len(backoff) + 1):
        try:
            return fn()
        except Exception as exc:
            if not is_rate_limit_error(exc) or attempt >= len(backoff):
                raise
            wait = backoff[attempt]
            print(f"[RateLimit 429] Waiting {wait}s before retry ({attempt + 1}/{len(backoff)})...", flush=True)
            time.sleep(wait)
    raise RuntimeError("Unreachable retry loop exit")


def _cache_key(*parts: str) -> str:
    return hashlib.sha256("\n".join(parts).encode("utf-8")).hexdigest()


def embed(
    texts: list[str],
    batch_size: int = 32,
    cache_dir: Path | None = None,
    embed_fn: Callable[[list[str]], list[list[float]]] | None = None,
    model_name: str | None = None,
) -> list[list[float]]:
    """Embed texts in batches, caching each vector to disk by SHA-256(model + text)."""
    if not texts:
        return []

    target_cache = cache_dir or DEFAULT_EMBED_CACHE
    target_cache.mkdir(parents=True, exist_ok=True)

    if embed_fn is None:
        client, detected_model, _ = get_gemini_client()
        active_model = model_name or detected_model

        def _api_batch(batch: list[str]) -> list[list[float]]:
            resp = call_with_rate_limit_retry(
                lambda: client.models.embed_content(model=active_model, contents=batch)
            )
            return [list(item.values) for item in resp.embeddings]

        batch_caller = _api_batch
    else:
        active_model = model_name or "custom-embedder"
        batch_caller = embed_fn

    results: list[list[float] | None] = [None] * len(texts)
    missing_indices: list[int] = []
    missing_texts: list[str] = []
    missing_paths: list[Path] = []

    for idx, text in enumerate(texts):
        path = target_cache / f"{_cache_key(active_model, text)}.json"
        if path.is_file():
            results[idx] = json.loads(path.read_text(encoding="utf-8"))
        else:
            missing_indices.append(idx)
            missing_texts.append(text)
            missing_paths.append(path)

    for start in range(0, len(missing_texts), batch_size):
        end = start + batch_size
        vectors = batch_caller(missing_texts[start:end])
        for offset, vec in enumerate(vectors):
            orig_idx = missing_indices[start + offset]
            missing_paths[start + offset].write_text(json.dumps(vec), encoding="utf-8")
            results[orig_idx] = vec

    return [vec for vec in results if vec is not None]


def generate_cached(
    system_prompt: str,
    user_prompt: str,
    cache_dir: Path | None = None,
    use_cache: bool = True,
) -> dict:
    """Call Gemini generation with optional disk caching, returning text, tokens, and latency."""
    from google.genai import types

    client, _, chat_model = get_gemini_client()
    target_cache = cache_dir or DEFAULT_CHAT_CACHE
    target_cache.mkdir(parents=True, exist_ok=True)
    cache_path = target_cache / f"{_cache_key(chat_model, system_prompt, user_prompt)}.json"

    if use_cache and cache_path.is_file():
        cached = json.loads(cache_path.read_text(encoding="utf-8"))
        cached["cached"] = True
        return cached

    start = time.perf_counter()
    resp = call_with_rate_limit_retry(
        lambda: client.models.generate_content(
            model=chat_model,
            contents=user_prompt,
            config=types.GenerateContentConfig(
                system_instruction=system_prompt,
                temperature=0,
                max_output_tokens=400,
            ),
        )
    )
    latency_ms = round((time.perf_counter() - start) * 1000.0, 2)
    usage = getattr(resp, "usage_metadata", None)
    in_tok = int(getattr(usage, "prompt_token_count", 0) or 0)
    out_tok = int(getattr(usage, "candidates_token_count", 0) or 0)
    payload = {
        "model": chat_model,
        "text": (resp.text or "").strip(),
        "input_tokens": in_tok,
        "output_tokens": out_tok,
        "latency_ms": latency_ms,
        "cached": False,
    }
    cache_path.write_text(json.dumps(payload), encoding="utf-8")
    return payload
