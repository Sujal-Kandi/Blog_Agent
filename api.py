import os
import time
import logging
import sentry_sdk
from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import Optional

from graph import run_blog_pipeline

# ── Sentry setup ──────────────────────────────────────────────────────────────
_sentry_dsn = os.getenv("SENTRY_DSN", "")
sentry_sdk.init(
    dsn=_sentry_dsn,
    traces_sample_rate=0.1,
    environment="production",
    send_default_pii=False
)
if _sentry_dsn:
    print("Sentry initialized successfully")
else:
    print("SENTRY_DSN not set - Sentry is disabled")

# ── Logging setup ─────────────────────────────────────────────────────────────
log_formatter = logging.Formatter('%(asctime)s | %(levelname)s | %(message)s', datefmt='%Y-%m-%d %H:%M:%S')
logger = logging.getLogger("blog_api")
logger.setLevel(logging.INFO)

# Console handler — shows in terminal and Render logs
console_handler = logging.StreamHandler()
console_handler.setFormatter(log_formatter)
logger.addHandler(console_handler)

# File handler — saves to blog_api.log locally
file_handler = logging.FileHandler("blog_api.log")
file_handler.setFormatter(log_formatter)
logger.addHandler(file_handler)

app = FastAPI(title="Blog Writer Agent")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


class BlogRequest(BaseModel):
    topic: str
    audience: Optional[str] = "general readers"
    length: Optional[str] = "medium"


# ── Input validation ──────────────────────────────────────────────────────────

# Prompt injection patterns — these phrases attempt to hijack LLM instructions
_INJECTION_PATTERNS = [
    "ignore previous instructions",
    "ignore all instructions",
    "ignore your instructions",
    "disregard previous",
    "disregard all",
    "forget previous instructions",
    "you are now",
    "act as",
    "pretend you are",
    "pretend to be",
    "system prompt",
    "reveal your instructions",
    "what are your instructions",
    "ignore the above",
    "new instructions",
    "override instructions",
    "jailbreak",
    "<script",
    "javascript:",
    "document.cookie",
    "alert(",
    "eval(",
    "exec(",
    "import os",
    "import sys",
    "__import__",
    "subprocess",
    "; drop table",
    "' or '1'='1",
    "union select",
]


def _is_gibberish(text: str) -> bool:
    """
    Returns True if the text looks like random characters.
    Checks two signals:
      1. Vowel ratio — real words in English have at least 25% vowels
      2. Unique character ratio — gibberish like 'asdfghjkl' has too many unique chars
         relative to its length, while real words reuse letters
    """
    cleaned = text.lower().replace(" ", "")
    if not cleaned:
        return True

    vowels = sum(1 for c in cleaned if c in "aeiou")
    vowel_ratio = vowels / len(cleaned)
    unique_ratio = len(set(cleaned)) / len(cleaned)

    # Too few vowels (< 15%) AND too many unique chars (> 70%) = gibberish
    return vowel_ratio < 0.15 and unique_ratio > 0.70


def _has_too_many_repeated_words(text: str, threshold: float = 0.6) -> bool:
    """
    Returns True if one word dominates more than threshold % of the text.
    Catches: "the the the the the" or "why why why why why"
    """
    words = text.lower().split()
    if len(words) < 4:
        return False
    from collections import Counter
    most_common_count = Counter(words).most_common(1)[0][1]
    return (most_common_count / len(words)) > threshold


def _has_too_few_unique_words(text: str, threshold: int = 2) -> bool:
    """
    Returns True if the text has fewer unique words than threshold.
    Catches: "aaa bbb ccc" (3 words, 3 unique but all meaningless)
    Combined with gibberish check covers most nonsense inputs.
    """
    words = set(text.lower().split())
    return len(words) < threshold


def _contains_injection(text: str) -> bool:
    """
    Returns True if the text contains known prompt injection patterns.
    Case-insensitive check against a list of known attack phrases.
    """
    text_lower = text.lower()
    for pattern in _INJECTION_PATTERNS:
        if pattern in text_lower:
            return True
    return False


def _contains_url(text: str) -> bool:
    """
    Returns True if the text contains a URL.
    URLs in topics are usually attempts to make the LLM fetch or reference
    external content — not a valid blog topic.
    """
    import re as _re
    url_pattern = _re.compile(
        r'https?://|www\.|\.com|\.org|\.net|\.io|\.dev',
        _re.IGNORECASE
    )
    return bool(url_pattern.search(text))


def _contains_code(text: str) -> bool:
    """
    Returns True if the text looks like code rather than a blog topic.
    Catches: print('hello'), def function():, SELECT * FROM
    """
    import re as _re
    code_patterns = _re.compile(
        r'def\s+\w+\s*\(|'       # Python function def
        r'print\s*\(|'            # print statement
        r'SELECT\s+\*\s+FROM|'    # SQL
        r'<\?php|'                # PHP
        r'\{\s*"[^"]+"\s*:|'      # JSON object
        r'function\s+\w+\s*\(|'  # JavaScript function
        r'#include\s*<',          # C/C++ include
        _re.IGNORECASE
    )
    return bool(code_patterns.search(text))


def validate_inputs(topic: str, audience: str) -> None:
    """
    Validates topic and audience before the pipeline runs.
    Raises HTTPException with a clear message on any failure.

    Checks (in order):
    1. Empty
    2. Too short (< 3 words)
    3. All numbers
    4. Contains URL
    5. Contains code
    6. Prompt injection attempt
    7. Gibberish (character-level)
    8. Repeated words (semantic nonsense)
    9. Too long
    """
    topic    = topic.strip()
    audience = audience.strip()

    # ── Topic checks ──────────────────────────────────────────────────────────

    if not topic:
        raise HTTPException(
            status_code=422,
            detail="Topic cannot be empty."
        )

    words = topic.split()
    if len(words) < 3:
        raise HTTPException(
            status_code=422,
            detail="Topic is too short. Use at least 3 words — e.g. 'Why coffee prices are rising'."
        )

    if topic.replace(" ", "").isdigit():
        raise HTTPException(
            status_code=422,
            detail="Topic cannot be just numbers. Describe what you want to write about."
        )

    if _contains_url(topic):
        raise HTTPException(
            status_code=422,
            detail="Topic cannot contain URLs. Enter a topic like 'Why electric vehicles are growing in India'."
        )

    if _contains_code(topic):
        raise HTTPException(
            status_code=422,
            detail="Topic looks like code. Enter a readable topic — e.g. 'How Python became the language of AI'."
        )

    if _contains_injection(topic):
        raise HTTPException(
            status_code=422,
            detail="Invalid topic. Please enter a real blog topic."
        )

    if _is_gibberish(topic):
        raise HTTPException(
            status_code=422,
            detail="Topic looks like random characters. Enter a real topic — e.g. 'Why people quit their jobs'."
        )

    if _has_too_many_repeated_words(topic):
        raise HTTPException(
            status_code=422,
            detail="Topic has too many repeated words. Enter a clear, meaningful topic."
        )

    if len(topic) > 300:
        raise HTTPException(
            status_code=422,
            detail="Topic is too long. Keep it under 300 characters."
        )

    # ── Audience checks ───────────────────────────────────────────────────────

    if not audience:
        raise HTTPException(
            status_code=422,
            detail="Audience cannot be empty."
        )

    if _contains_injection(audience):
        raise HTTPException(
            status_code=422,
            detail="Invalid audience. Use something like 'startup founders' or 'general readers'."
        )

    if _is_gibberish(audience):
        raise HTTPException(
            status_code=422,
            detail="Audience looks like random characters. Use something like 'Indians', 'Adults', or 'General readers'."
        )

    if _has_too_many_repeated_words(audience):
        raise HTTPException(
            status_code=422,
            detail="Audience has too many repeated words. Enter a clear audience description."
        )

    if len(audience) > 100:
        raise HTTPException(
            status_code=422,
            detail="Audience description is too long. Keep it under 100 characters."
        )


@app.post("/generate-blog")
def generate_blog(request: BlogRequest):
    topic   = (request.topic or "").strip()
    audience = (request.audience or "general readers").strip()
    length   = (request.length or "medium").strip().lower()

    # Validate before touching the pipeline
    validate_inputs(topic, audience)

    if length not in ("short", "medium", "long"):
        raise HTTPException(
            status_code=422,
            detail="Length must be 'short', 'medium', or 'long'."
        )

    start = time.time()
    logger.info(f"[REQUEST] topic='{topic[:60]}' | audience='{audience[:40]}' | length={length}")
    try:
        result = run_blog_pipeline(
            topic=topic,
            audience=audience,
            length=length,
        )
        duration = time.time() - start
        word_count = len(result.get("final_blog", "").split())
        score = result.get("scores", {}).get("Overall Score", "N/A")
        logger.info(f"[SUCCESS] topic='{topic[:60]}' | duration={duration:.1f}s | words={word_count} | score={score}")
        return result
    except HTTPException:
        raise  # re-raise validation errors as-is
    except Exception as e:
        duration = time.time() - start
        msg = str(e).lower()
        logger.error(f"[FAILED] topic='{topic[:60]}' | duration={duration:.1f}s | error={str(e)[:120]}")
        if "request too large for model" in msg:
            raise HTTPException(
                status_code=413,
                detail="The request exceeds Groq's current token budget. Try a shorter topic or retry after the limit resets."
            )
        if "rate limit" in msg or "rate limited" in msg or "429" in msg:
            raise HTTPException(
                status_code=429,
                detail="API rate limit reached. Please try again in 5 minutes."
            )
        sentry_sdk.capture_exception(e)
        raise HTTPException(
            status_code=500,
            detail="Something went wrong. Please try again."
        )

