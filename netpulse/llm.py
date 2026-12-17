"""
One place for all Gemini calls, with production basics:
  - a time limit on every request, so a hung call can't block the user
  - quick retries on busy / rate-limit errors
  - fallback to another FAST model if the main one is overloaded
"""
import time

from netpulse import config

FALLBACK_MODELS = ["gemini-3.1-flash-lite", "gemini-3.6-flash"]   # fast first, stronger last
TIMEOUT_MS = 30_000
_client = None


def client():
    global _client
    if _client is None:
        from google import genai
        from google.genai import types
        _client = genai.Client(api_key=config.GEMINI_API_KEY, http_options=types.HttpOptions(timeout=TIMEOUT_MS))
    return _client


RETRYABLE = ("503", "429", "500", "UNAVAILABLE", "RESOURCE_EXHAUSTED", "timed out", "Timeout", "deadline")


def generate(contents, cfg=None, retries=2):
    """generate_content with a time limit, quick retries and model fallback."""
    last = None
    models = [config.GEMINI_MODEL, *[m for m in FALLBACK_MODELS if m != config.GEMINI_MODEL]]
    for model in models:
        for attempt in range(retries):
            try:
                return client().models.generate_content(model=model, contents=contents, config=cfg)
            except Exception as e:
                last = e
                if not any(code in str(e) or code in type(e).__name__ for code in RETRYABLE):
                    raise
                time.sleep(1 + attempt)
    raise last
