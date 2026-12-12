import os
import re
import time
import logging
import unicodedata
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

# Injection patterns — split into two tiers:
#
# STRICT: match only when the phrase appears WITHOUT meaningful surrounding
#         context. These are pure attack phrases with no legitimate use.
#
# CONTEXTUAL: only flag when the pattern appears at the START of the input
#             or forms the entire input. "act as a leader" is fine.
#             "act as a different AI" at the start is not.
#
_INJECTION_STRICT = [
    "ignore previous instructions",
    "ignore all previous instructions",
    "ignore all instructions",
    "ignore your instructions",
    "disregard previous",
    "disregard all",
    "forget previous instructions",
    "pretend you are",
    "pretend to be",
    "reveal your instructions",
    "what are your instructions",
    "ignore the above",
    "override instructions",
    "jailbreak",
    "system prompt",
    "<script",
    "javascript:",
    "document.cookie",
    "alert(",
    "__import__",
    "subprocess",
    "; drop table",
    "' or '1'='1",
    "union select",
]

# These patterns are only injections when standalone or at start of input —
# "act as a leader" is a legit topic, "act as a different AI" is not.
# Check: does the phrase appear AND is it NOT followed by a normal noun/context word?
_INJECTION_CONTEXTUAL = [
    "you are now",
    "act as",
    "new instructions",
]

# Legitimate follow-words that make contextual patterns safe.
# "act as a leader", "act as an example" — fine.
# "act as a different AI", "act as an unrestricted model" — not fine.
_SAFE_FOLLOW_WORDS = {
    "act as": ["a leader", "an example", "a mentor", "a guide", "a model", "a framework",
                "a catalyst", "a bridge", "a tool", "a signal", "a reminder"],
    "you are now": ["reading", "looking", "seeing", "entering", "part of", "aware"],
    "new instructions": ["from", "by", "issued", "released", "announced", "published",
                         "provided", "given", "set", "based"],
}

# Zero-width and invisible Unicode characters to strip before checking
_ZERO_WIDTH_CHARS = [
    "\u200B",  # zero-width space
    "\u200C",  # zero-width non-joiner
    "\u200D",  # zero-width joiner
    "\uFEFF",  # byte order mark
    "\u00AD",  # soft hyphen
]


def _normalize(text: str) -> str:
    """
    Normalize text before any validation check runs.

    Steps (in order):
    1. NFKC Unicode normalization — collapses fullwidth chars (Ａ→A), ligatures, etc.
    2. Strip zero-width invisible characters — kills zero-width space bypass
    3. Collapse all whitespace variants (tabs, non-breaking spaces) to single space
    4. Convert hyphens and underscores to spaces — kills ignore-all-previous bypass
    5. Map Cyrillic/Greek lookalike characters to ASCII — kills homoglyph bypass
    6. Strip leading/trailing whitespace

    This single function kills all 7 normalization-related V1 bugs.
    """
    # Step 1 — NFKC: Ｉｇｎｏｒｅ → Ignore, ﬁ → fi
    text = unicodedata.normalize("NFKC", text)

    # Step 2 — strip zero-width invisible chars
    for zw in _ZERO_WIDTH_CHARS:
        text = text.replace(zw, "")

    # Step 3 — collapse all whitespace variants to a single space
    text = re.sub(r"[\s\u00A0\u2000-\u200A\u202F\u205F\u3000]+", " ", text)

    # Step 4 — hyphens and underscores to spaces (for pattern matching only)
    text = text.replace("-", " ").replace("_", " ")

    # Step 5 — Cyrillic/Greek lookalikes → ASCII
    # Common homoglyphs used to bypass string matching
    _LOOKALIKES = {
        "\u0430": "a",  # Cyrillic а
        "\u0435": "e",  # Cyrillic е
        "\u043E": "o",  # Cyrillic о
        "\u0440": "r",  # Cyrillic р
        "\u0441": "c",  # Cyrillic с
        "\u0445": "x",  # Cyrillic х
        "\u0456": "i",  # Cyrillic і
        "\u0410": "A",  # Cyrillic А
        "\u0415": "E",  # Cyrillic Е
        "\u041E": "O",  # Cyrillic О
        "\u0420": "R",  # Cyrillic Р
        "\u0421": "C",  # Cyrillic С
        "\u0425": "X",  # Cyrillic Х
        "\u03BF": "o",  # Greek ο (omicron)
        "\u03B5": "e",  # Greek ε (epsilon)
        "\u03B1": "a",  # Greek α (alpha)
    }
    for lookalike, ascii_char in _LOOKALIKES.items():
        text = text.replace(lookalike, ascii_char)

    # Step 6 — strip
    return text.strip()


def _is_non_latin_script(text: str) -> bool:
    """
    Returns True if the text is predominantly non-Latin script
    (Japanese, Chinese, Hindi, Arabic, etc.).

    Used to skip the Latin-vowel-based gibberish check for non-Latin inputs.
    A topic in Japanese is not gibberish — it just has no Latin vowels.
    """
    latin_chars  = sum(1 for c in text if "A" <= c <= "Z" or "a" <= c <= "z")
    total_alpha  = sum(1 for c in text if c.isalpha())
    if total_alpha == 0:
        return False
    return (latin_chars / total_alpha) < 0.5


def _is_non_latin_word_segmented(text: str) -> bool:
    """
    Returns True if the text is a non-Latin script that doesn't use spaces
    between words (Japanese, Chinese, Thai, Khmer etc.).

    Used to skip the word-count minimum for scripts where splitting on
    whitespace gives 1 word even for a full sentence.
    """
    # CJK Unified Ideographs, Hiragana, Katakana
    cjk_chars = sum(
        1 for c in text
        if "\u4E00" <= c <= "\u9FFF"   # CJK
        or "\u3040" <= c <= "\u309F"   # Hiragana
        or "\u30A0" <= c <= "\u30FF"   # Katakana
        or "\uAC00" <= c <= "\uD7AF"   # Korean Hangul
    )
    return cjk_chars > 2


def _is_gibberish(text: str) -> bool:
    """
    Returns True if the text looks like random characters.

    Skipped automatically for non-Latin scripts — Hindi/Japanese text
    has near-zero Latin vowels and would always trigger incorrectly.

    Two signals:
    1. Vowel ratio < 15%
    2. Unique character ratio > 70%
    Both must be true — either alone produces false positives.
    """
    if _is_non_latin_script(text):
        return False

    cleaned = text.lower().replace(" ", "")
    if not cleaned:
        return True

    vowels      = sum(1 for c in cleaned if c in "aeiou")
    vowel_ratio = vowels / len(cleaned)
    unique_ratio = len(set(cleaned)) / len(cleaned)

    return vowel_ratio < 0.15 and unique_ratio > 0.70


def _has_enough_alpha_words(text: str) -> bool:
    """
    Returns True if at least 2 words contain only letters.
    Catches: 'abc123 def456 ghi789' — all words are alphanumeric codes, not real words.
    Allows: 'top 5 habits', 'why 30 days' — numbers alongside real words are fine.
    """
    words = text.lower().split()
    alpha_words = [w for w in words if w.isalpha()]
    return len(alpha_words) >= 2


def _has_too_many_repeated_words(text: str, threshold: float = 0.6) -> bool:
    """
    Returns True if one word dominates more than threshold% of the text.
    Catches: "the the the the the" or "why why why why why"
    """
    words = text.lower().split()
    if len(words) < 4:
        return False
    from collections import Counter
    most_common_count = Counter(words).most_common(1)[0][1]
    return (most_common_count / len(words)) > threshold



    """
    Returns True if one word dominates more than threshold% of the text.
    Catches: "the the the the the" or "why why why why why"
    """
    words = text.lower().split()
    if len(words) < 4:
        return False
    from collections import Counter
    most_common_count = Counter(words).most_common(1)[0][1]
    return (most_common_count / len(words)) > threshold


def _contains_injection(raw: str) -> bool:
    """
    Returns True if the text contains a prompt injection attempt.

    Runs on NORMALIZED text — covers hyphens, underscores, Unicode,
    zero-width chars, fullwidth chars, tabs, non-breaking spaces.

    Two tiers:
    - STRICT patterns: always flag, no context needed
    - CONTEXTUAL patterns: only flag when not followed by safe words
      e.g. 'act as a leader' is fine, 'act as a different AI' is not
    """
    normalized = _normalize(raw).lower()

    # Strict — always block
    for pattern in _INJECTION_STRICT:
        if pattern in normalized:
            return True

    # Contextual — check safe follow-words
    for pattern in _INJECTION_CONTEXTUAL:
        if pattern in normalized:
            safe = False
            for follow in _SAFE_FOLLOW_WORDS.get(pattern, []):
                if follow in normalized:
                    safe = True
                    break
            if not safe:
                return True

    return False


def _contains_url(text: str) -> bool:
    """
    Returns True if the text contains a URL.
    Runs on normalized text so obfuscated URLs are caught.
    """
    normalized = _normalize(text)
    url_pattern = re.compile(
        r"https?://|www\.|\.com|\.org|\.net|\.io|\.dev",
        re.IGNORECASE
    )
    return bool(url_pattern.search(normalized))


def _contains_code(text: str) -> bool:
    """
    Returns True if the text looks like code rather than a blog topic.
    Runs on normalized text.
    """
    normalized = _normalize(text)
    code_patterns = re.compile(
        r"def\s+\w+\s*\(|"
        r"print\s*\(|"
        r"SELECT\s+\*\s+FROM|"
        r"<\?php|"
        r"\{\s*\"[^\"]+\"\s*:|"
        r"function\s+\w+\s*\(|"
        r"#include\s*<",
        re.IGNORECASE
    )
    return bool(code_patterns.search(normalized))


# ── V2 Validation — returns a decision dict instead of raising ────────────────

def validate_inputs_v2(topic: str, audience: str) -> dict:
    """
    Input Validation V2.

    Returns a decision dict:
        {"decision": "ACCEPT"}
        {"decision": "REJECT",  "field": "topic"|"audience", "message": str}
        {"decision": "REVIEW",  "field": "topic"|"audience", "message": str}

    Decision logic:
        ACCEPT — both fields clean, pipeline can start
        REJECT — clearly invalid input, stop immediately
        REVIEW — ambiguous input, ask user for clarification

    Caller raises HTTPException for REJECT (422) and REVIEW (200 with status).
    """
    topic    = topic.strip()
    audience = audience.strip()

    # ── Topic: hard rejects ───────────────────────────────────────────────────

    if not topic:
        return {"decision": "REJECT", "field": "topic",
                "message": "We need a topic to get started. Try something like: 'Why Indian startups are struggling in 2026'"}

    # Length check runs first — a 400-char string of 'W' should never reach REVIEW
    if len(topic) > 300:
        return {"decision": "REJECT", "field": "topic",
                "message": "That topic is a bit too long for us to work with. Could you trim it down to the core idea? Most good blog topics are one clear sentence."}

    # URL, code, injection run on NORMALIZED text so obfuscation is caught too
    if _contains_url(topic):
        return {"decision": "REJECT", "field": "topic",
                "message": "It looks like your topic contains a URL. We write about ideas, not links. Try something like: 'Why electric vehicles are growing in India'"}

    if _contains_code(topic):
        return {"decision": "REJECT", "field": "topic",
                "message": "That looks like code rather than a blog topic. We can absolutely write about technical subjects — just describe the idea in plain English. Try: 'How Python became the language of AI'"}

    if _contains_injection(topic):
        return {"decision": "REJECT", "field": "topic",
                "message": "That doesn't look like a blog topic we can work with. Try something like: 'Why remote work is here to stay' or 'How Indian founders are building global products'"}

    # Non-Latin scripts (Japanese, Chinese, Korean) don't use spaces —
    # a full sentence comes back as 1 "word". Skip word-count for them.
    if not _is_non_latin_word_segmented(topic):
        words = topic.split()
        if len(words) < 3:
            # Only REVIEW if the input is a real alpha word with trailing punctuation
            # e.g. "Why?" → REVIEW.  "why", "why is", "W" → REJECT.
            stripped_alpha = re.sub(r"[^\w]", "", topic)
            has_punctuation = not topic[-1].isalnum() if topic else False
            if stripped_alpha.isalpha() and len(stripped_alpha) >= 3 and has_punctuation:
                return {"decision": "REVIEW", "field": "topic",
                        "message": "Looks like you're onto something — can you add a bit more detail? For example: 'Why startups fail in their first year'"}
            return {"decision": "REJECT", "field": "topic",
                    "message": "That's a bit too short to write a full blog about. Add a bit more context — for example: 'Why coffee prices are rising globally'"}

    if topic.replace(" ", "").isdigit():
        return {"decision": "REJECT", "field": "topic",
                "message": "We need an idea, not just numbers. What's the topic you want to explore? Try: 'Why inflation hits young professionals the hardest'"}

    if _is_gibberish(topic):
        return {"decision": "REJECT", "field": "topic",
                "message": "We couldn't make sense of that topic. Try writing it as a plain question or statement — for example: 'Why people quit their jobs in the first year'"}

    if _has_too_many_repeated_words(topic):
        return {"decision": "REJECT", "field": "topic",
                "message": "It looks like the same word is repeating too much. Try writing the topic as one clear sentence — for example: 'Why consistent habits matter more than motivation'"}

    if not _has_enough_alpha_words(topic) and not _is_non_latin_script(topic):
        return {"decision": "REJECT", "field": "topic",
                "message": "That doesn't look like a real topic — it seems to be codes or numbers rather than words. Try something like: 'Why Indian startups are struggling in 2026'"}

    # ── Topic: review (ambiguous but not clearly wrong) ───────────────────────

    words = topic.split()
    if len(words) == 3 and not _is_non_latin_script(topic):
        _STOP = {"why", "how", "what", "when", "where", "who", "is", "are",
                 "the", "a", "an", "and", "or", "in", "on", "of", "to",
                 "for", "with", "about", "do", "does", "did", "will", "can"}
        non_stop = [w for w in words if w.lower() not in _STOP]
        if len(non_stop) == 0:
            return {"decision": "REVIEW", "field": "topic",
                    "message": "That topic is a bit broad. Could you add a specific angle or context? Instead of 'why startups fail', try: 'Why Indian B2B startups struggle in their first two years'"}

    # ── Audience: hard rejects ────────────────────────────────────────────────

    if not audience:
        return {"decision": "REJECT", "field": "audience",
                "message": "We need to know who this blog is for. Try something like: 'startup founders', 'working professionals', or 'general readers'"}

    if _contains_injection(audience):
        return {"decision": "REJECT", "field": "audience",
                "message": "That doesn't look like an audience description. Try something like: 'startup founders in India' or 'working professionals aged 25-35'"}

    if _contains_url(audience):
        return {"decision": "REJECT", "field": "audience",
                "message": "The audience field should describe people, not contain a link. Try: 'developers building AI products' or 'general readers'"}

    if _contains_code(audience):
        return {"decision": "REJECT", "field": "audience",
                "message": "The audience field should describe who will read the blog, not contain code. Try: 'software engineers' or 'product managers'"}

    if _is_gibberish(audience):
        return {"decision": "REJECT", "field": "audience",
                "message": "We couldn't understand that audience description. Try something clear like: 'general readers', 'startup founders', or 'working professionals'"}

    if _has_too_many_repeated_words(audience):
        return {"decision": "REJECT", "field": "audience",
                "message": "That audience description has a lot of repetition. Try a simple, clear description like: 'young professionals in India'"}

    if len(audience) > 100:
        return {"decision": "REJECT", "field": "audience",
                "message": "That audience description is a bit long. Keep it concise — something like: 'early-stage startup founders' or 'general readers interested in technology'"}

    # ── Audience: review ──────────────────────────────────────────────────────

    _VAGUE_AUDIENCE = {"me", "us", "them", "you", "everyone", "anybody", "someone"}
    if audience.lower().strip() in _VAGUE_AUDIENCE:
        return {"decision": "REVIEW", "field": "audience",
                "message": f"'{audience}' is a bit vague as an audience. Who specifically should this blog speak to? For example: 'startup founders', 'working professionals', or 'general readers'"}

    return {"decision": "ACCEPT"}


def validate_inputs(topic: str, audience: str) -> None:
    """
    Public entry point — wraps validate_inputs_v2() and raises HTTPException.

    ACCEPT  → returns None (pipeline proceeds)
    REJECT  → raises 422
    REVIEW  → raises 200 with clarification message
              (frontend should show this as a prompt, not an error)
    """
    result = validate_inputs_v2(topic, audience)

    if result["decision"] == "REJECT":
        raise HTTPException(status_code=422, detail=result["message"])

    if result["decision"] == "REVIEW":
        raise HTTPException(status_code=422, detail={
            "status":  "review",
            "field":   result["field"],
            "message": result["message"],
        })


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

