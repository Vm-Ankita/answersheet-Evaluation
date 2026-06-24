import os
import time
import logging
from google import genai
from dotenv import load_dotenv

load_dotenv()

# ── Logger ────────────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("gemini_client")

_client = None
MODEL = "gemini-2.5-flash"


def get_gemini_client() -> genai.Client:
    global _client
    if _client is None:
        api_key = os.getenv("GEMINI_API_KEY")
        if not api_key:
            raise ValueError("GEMINI_API_KEY not set in environment variables.")
        _client = genai.Client(api_key=api_key)
        logger.info("Gemini client initialised.")
    return _client


def generate_with_retry(client, model: str, contents, max_retries: int = 3, delay: int = 8):
    """
    Call Gemini with automatic retry on 503/overload errors.
    Waits 8s, 16s, 24s between attempts.
    Logs every attempt and failure reason.
    """
    for attempt in range(1, max_retries + 1):
        try:
            logger.info(f"Gemini call — attempt {attempt}/{max_retries} (model={model})")
            response = client.models.generate_content(model=model, contents=contents)
            logger.info(f"Gemini call succeeded on attempt {attempt}.")
            return response

        except Exception as e:
            error_str = str(e)
            is_retryable = (
                "503" in error_str
                or "UNAVAILABLE" in error_str
                or "high demand" in error_str
                or "overloaded" in error_str.lower()
                or "429" in error_str
                or "RESOURCE_EXHAUSTED" in error_str
            )

            logger.error(
                f"Gemini call failed on attempt {attempt}/{max_retries}. "
                f"Retryable: {is_retryable}. "
                f"Error: {error_str}"
            )

            if is_retryable and attempt < max_retries:
                wait = delay * attempt   # 8s, 16s, 24s
                logger.warning(f"Retrying in {wait}s...")
                time.sleep(wait)
                continue

            # Not retryable or out of retries — raise with clear message
            logger.critical(
                f"Gemini API permanently failed after {attempt} attempt(s). "
                f"Cause: {error_str}"
            )
            raise RuntimeError(
                f"Gemini API failed after {attempt} attempt(s). "
                f"Cause: {error_str}"
            ) from e

    raise RuntimeError(f"Gemini API unavailable after {max_retries} retries.")