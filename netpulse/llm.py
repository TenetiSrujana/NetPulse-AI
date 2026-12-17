"""
One place for all Gemini calls, with production basics: retries with back-off on busy/timeout
errors, and a fallback model if the main one stays unavailable.
"""
import time

from netpulse import config

FALLBACK_MODELS = ["gemini-3.6-flash", "gemini-3.5-flash"]
_client = None


def client():
    global _client
    if _client is None:
        from google import genai
        _client = genai.Client(api_key=config.GEMINI_API_KEY)
    return _client


def generate(contents, cfg=None, retries=3):
    """generate_content with retries (503/429/timeouts) and model fallback. Returns the response."""
    last = None
    for model in [config.GEMINI_MODEL, *[m for m in FALLBACK_MODELS if m != config.GEMINI_MODEL]]:
        for attempt in range(retries):
            try:
                return client().models.generate_content(model=model, contents=contents, config=cfg)
            except Exception as e:  # busy, rate-limited or network error: wait and retry, then try the next model
                last = e
                msg = str(e)
                if not any(code in msg for code in ("503", "429", "UNAVAILABLE", "RESOURCE_EXHAUSTED", "timed out", "500")):
                    raise
                time.sleep(2 * (attempt + 1))
    raise last
