import os
from dotenv import load_dotenv

load_dotenv()

# LangSmith — must be set before importing LangChain/LangGraph
os.environ["LANGCHAIN_TRACING_V2"] = "true"
os.environ["LANGCHAIN_ENDPOINT"]   = os.getenv("LANGCHAIN_ENDPOINT", "https://api.smith.langchain.com")
os.environ["LANGCHAIN_API_KEY"]    = os.getenv("LANGCHAIN_API_KEY", "")
os.environ["LANGCHAIN_PROJECT"]    = os.getenv("LANGCHAIN_PROJECT", "Blog_Agent")

from typing import Callable, ParamSpec, TypeVar, TypedDict, Any
from langgraph.graph import StateGraph, END

from agent import (
    plan_blog,
    research,
    analyze_competitor_gap,
    extract_insights,
    narrative_architect,
    generate_opening_hook,
    generate_ending,
    write_blog,
    audit_facts,
    forbidden_pattern_filter,
    grounding_score,
    critique_and_rewrite,
    targeted_revision,
    fix_cliches,
    generate_seo,
    generate_extras,
    generate_citations,
    score_blog,
    cancel_pipeline,
    reset_pipeline,
)
from memory import retrieve_memory, store_memory
from research_engine import ClaimRegistry

# ── Pipeline reporter — local dev tool, optional on production ────────────────
try:
    from pipeline_reporter import PipelineTracker
    _REPORTER_AVAILABLE = True
except ImportError:
    _REPORTER_AVAILABLE = False
    class PipelineTracker:
        """Stub — pipeline_reporter not installed. No-op on all calls."""
        def node_start(self, *args, **kwargs): pass
        def node_end(self, *args, **kwargs): pass
        def generate_report(self, *args, **kwargs): pass

# ── Global tracker — reset at the start of every run ─────────────────────────
_tracker: PipelineTracker = PipelineTracker()


# ── State ────────────────────────────────────────────────────────────────────

class BlogState(TypedDict):
    topic: str
    audience: str
    length: str

    plan: str
    gap: str
    research_data: str
    facts: str
    memory: str
    claim_registry: Any   # ClaimRegistry object from research_engine

    # new elite nodes
    insights: str
    hook: str
    narrative: str      # Narrative Architect beat-by-beat outline

    draft: str
    critique: str
    final_blog: str
    seo: dict
    extras: dict
    scores: dict
    filter_violations: list   # violations found by forbidden_pattern_filter
    grounding_report: dict    # per-section grounding scores

    iteration: int
    max_iterations: int


# ── Node wrapper — cancels the whole pipeline on any node failure ─────────────

P = ParamSpec("P")
R = TypeVar("R")


def _guarded(fn: Callable[P, R]) -> Callable[P, R]:
    """Decorator that cancels the pipeline if the node raises."""
    def wrapper(*args: P.args, **kwargs: P.kwargs) -> R:
        try:
            return fn(*args, **kwargs)
        except Exception:
            cancel_pipeline()
            raise
    return wrapper


# ── Nodes ────────────────────────────────────────────────────────────────────

@_guarded
def node_plan(state: BlogState) -> BlogState:
    _tracker.node_start("planner", {
        "input_topic":    state["topic"],
        "input_audience": state["audience"],
        "input_length":   state["length"],
    })
    state["plan"] = plan_blog(state["topic"], state["audience"])
    import re as _re
    topic_type = ""
    _type_patterns = [
        r'\|\s*\*{0,2}Topic Type\*{0,2}\s*\|\s*\*{0,2}([A-Za-z]+)\*{0,2}\s*\|',
        r'\*{0,2}Topic Type\*{0,2}\s*[:\s]+\*{0,2}([A-Za-z]+)\*{0,2}',
        r'topic type[:\s]+([A-Za-z_]+)',
    ]
    for _pat in _type_patterns:
        _m = _re.search(_pat, state["plan"], _re.IGNORECASE)
        if _m:
            topic_type = _m.group(1).strip()
            break
    # Extract tension for display
    tension_m = _re.search(r"reader.s current belief[:\s]+([^\n]+)", state["plan"], _re.IGNORECASE)
    tension   = tension_m.group(1).strip()[:200] if tension_m else ""
    _tracker.node_end("planner", {
        "output_topic_type":        topic_type,
        "output_reader_belief":     tension,
        "output_plan_chars":        len(state["plan"]),
        "output_plan_words":        len(state["plan"].split()),
        "output_plan_preview":      state["plan"][:300],
    })
    return state

@_guarded
def node_research(state: BlogState) -> dict:
    _tracker.node_start("research", {
        "input_topic":          state["topic"],
        "input_competitor_gap": state.get("gap", "")[:100] or "none",
    })
    dossier, raw_facts, registry = research(state["topic"], state.get("gap", ""))
    confirmed = len([e for e in registry.entries if e.confidence == "confirmed"]) if registry and hasattr(registry, "entries") else 0
    single    = len([e for e in registry.entries if e.confidence == "single_source"]) if registry and hasattr(registry, "entries") else 0
    disputed  = len([e for e in registry.entries if e.confidence == "disputed"]) if registry and hasattr(registry, "entries") else 0
    # Sample 3 confirmed claims for display
    sample_claims = []
    if registry and hasattr(registry, "entries"):
        for e in registry.entries[:5]:
            sample_claims.append(f"[{e.id}] [{e.confidence}] {e.claim[:100]}")
    _tracker.node_end("research", {
        "output_dossier_chars":        len(dossier),
        "output_dossier_words":        len(dossier.split()),
        "output_claims_confirmed":     confirmed,
        "output_claims_single_source": single,
        "output_claims_disputed":      disputed,
        "output_total_claims":         confirmed + single + disputed,
        "output_sample_claims":        sample_claims,
        "output_dossier_preview":      dossier[:400],
    })
    return {
        "research_data": dossier,
        "facts": raw_facts,
        "claim_registry": registry,
    }

@_guarded
def node_competitor_gap(state: BlogState) -> dict:
    _tracker.node_start("competitor_gap", {"input_topic": state["topic"]})
    gap = analyze_competitor_gap(state["topic"])
    _tracker.node_end("competitor_gap", {
        "output_gap_chars":   len(gap),
        "output_gap_preview": gap[:300] if gap else "No gap found — search returned empty",
    })
    return {"gap": gap}

@_guarded
def node_retrieve_memory(state: BlogState) -> BlogState:
    _tracker.node_start("retrieve_memory", {"input_query": state["topic"]})
    state["memory"] = retrieve_memory(state["topic"])
    memory_found = bool(state["memory"] and len(state["memory"].strip()) > 10)
    _tracker.node_end("retrieve_memory", {
        "output_memory_found":   memory_found,
        "output_memory_chars":   len(state["memory"]),
        "output_memory_preview": state["memory"][:300] if state["memory"] else "empty — DISABLE_MEMORY=true in production",
    })
    return state

@_guarded
def node_insights(state: BlogState) -> dict:
    _tracker.node_start("insights", {
        "input_research_chars": len(state.get("research_data", "")),
        "input_plan_chars":     len(state.get("plan", "")),
    })
    result = extract_insights(
        state["topic"],
        state["research_data"],
        state["plan"],
    )
    import re as _re
    thesis_m = _re.search(r'CORE THESIS[:\s]+(.+)', result, _re.IGNORECASE)
    thesis = thesis_m.group(1).strip()[:200] if thesis_m else ""
    _tracker.node_end("insights", {
        "output_core_thesis":      thesis,
        "output_insights_chars":   len(result),
        "output_insights_preview": result[:400],
    })
    return {"insights": result}


@_guarded
def node_narrative_architect(state: BlogState) -> dict:
    _tracker.node_start("narrative_architect", {
        "input_insights_chars": len(state.get("insights", "")),
        "input_length":         state["length"],
    })
    result = narrative_architect(
        topic=state["topic"],
        audience=state["audience"],
        insights=state.get("insights", ""),
        plan=state["plan"],
        length=state["length"],
    )
    import re as _re
    arc_m    = _re.search(r'EMOTIONAL ARC[^\n]*:\s*([^\n]+)', result, _re.IGNORECASE)
    anchor_m = _re.search(r'STORY ANCHOR[^\n]*:\s*([^\n]+)', result, _re.IGNORECASE)
    thesis_m = _re.search(r'CORE THESIS[^\n]*:\s*([^\n]+)', result, _re.IGNORECASE)
    arc    = arc_m.group(1).strip()[:200]    if arc_m    else ""
    anchor = anchor_m.group(1).strip()[:200] if anchor_m else ""
    thesis = thesis_m.group(1).strip()[:200] if thesis_m else ""
    _tracker.node_end("narrative_architect", {
        "output_emotional_arc":    arc,
        "output_story_anchor":     anchor,
        "output_core_thesis":      thesis,
        "output_narrative_chars":  len(result),
        "output_narrative_preview": result[:400],
    })
    return {"narrative": result}


@_guarded
def node_hook(state: BlogState) -> dict:
    """
    Opening Hook Generator — produces 5 candidate opening sentences, picks sharpest.
    The opening is the hardest sentence to write and the most important.
    Now runs AFTER the Narrative Architect so the hook is the first beat of the
    story arc — not a standalone grabber that may drift from the blueprint.
    Passes the narrative to generate_opening_hook so it can align with the
    story spine and emotional arc before committing to a first sentence.
    """
    _tracker.node_start("hook", {
        "input_narrative_chars": len(state.get("narrative", "")),
        "input_insights_chars":  len(state.get("insights", "")),
        "note": "generates 5 candidates, picks sharpest — now aligned to narrative blueprint",
    })
    result = generate_opening_hook(
        state["topic"],
        state.get("insights", ""),
        state["plan"],
        state["audience"],
        state.get("narrative", ""),
    )
    _tracker.node_end("hook", {
        "output_chosen_hook":       result,
        "output_hook_word_count":   len(result.split()) if result else 0,
    })
    return {"hook": result}


@_guarded
def node_ending(state: BlogState) -> dict:
    """
    Ending Generator — replaces the final paragraph of the blog with a sharper close.
    """
    import re as _re
    import logging as _logging
    _log = _logging.getLogger("blog_agent")

    draft = state["final_blog"]
    plan  = state.get("plan", "")

    # Detect topic type for tracker details — handle all planner formats
    _type_patterns = [
        r'\|\s*\*{0,2}Topic Type\*{0,2}\s*\|\s*\*{0,2}([A-Za-z]+)\*{0,2}\s*\|',
        r'\*{0,2}Topic Type\*{0,2}\s*[:\s]+\*{0,2}([A-Za-z]+)\*{0,2}',
        r'topic type[:\s]+([A-Za-z]+)',
    ]
    topic_type = "general"
    for _pat in _type_patterns:
        _tm = _re.search(_pat, plan, _re.IGNORECASE)
        if _tm:
            topic_type = _tm.group(1).strip().lower()
            break

    _tracker.node_start("ending", {
        "input_blog_words":    len(draft.split()),
        "input_topic_type":    topic_type,
        "input_register":      "grounded (Verdict/Implication/UncomfortableTruth)" if topic_type in {"analytical","business","educational","science","health","opinion","technical"} else "narrative (CircleBack/EarnedSilence)",
        "strategy":            "generates 3 candidates → picks best → REPLACES last paragraph",
    })

    ending = generate_ending(
        draft,
        state["topic"],
        state.get("insights", ""),
        state.get("narrative", ""),
        plan,
    )

    if not ending or not ending.strip():
        _log.warning("[ENDING] Empty result — keeping original ending")
        _tracker.node_end("ending", {"result": "empty — kept original"}, status="skipped")
        return {"final_blog": draft}

    # Strip label artifacts that may have leaked through
    label_pattern = _re.compile(
        r'^(ENDING\s+[A-C]|CHOSEN ENDING|FINAL TEXT|OPTION\s+[A-C]|---CHOSEN---|'
        r'VERDICT:|IMPLICATION:|UNCOMFORTABLE TRUTH:|CIRCLE BACK:|EARNED SILENCE:|'
        r'REFRAME:|CHALLENGE:|HARD TRUTH:).*$',
        _re.IGNORECASE | _re.MULTILINE
    )
    ending_clean = label_pattern.sub("", ending).strip()
    ending_clean = _re.sub(r'\n{3,}', '\n\n', ending_clean).strip()

    if not ending_clean:
        _log.warning("[ENDING] Ending was all labels after stripping — keeping original")
        _tracker.node_end("ending", {"result": "all labels stripped — kept original"}, status="skipped")
        return {"final_blog": draft}

    # ── Split: body (everything up to and including the last section heading
    #    and its body paragraphs) vs the final closing paragraph. ─────────────
    #
    # Algorithm:
    #   - Split the blog by double-newlines into paragraph blocks.
    #   - Walk backwards to find the last non-empty, non-heading paragraph.
    #   - That is the "last paragraph" we replace.
    #   - Everything before it is the "body" we keep untouched.
    #
    # Edge case: if the last section only has one paragraph (the heading +
    # one body paragraph), we keep the heading and replace only the body paragraph.

    paragraphs = draft.split("\n\n")
    # Find the last non-empty, non-heading block
    last_para_idx = None
    for i in range(len(paragraphs) - 1, -1, -1):
        block = paragraphs[i].strip()
        if block and not block.startswith("#"):
            last_para_idx = i
            break

    if last_para_idx is None:
        # Couldn't find a replaceable paragraph — fall back to append
        _log.warning("[ENDING] Could not locate last paragraph — falling back to append")
        new_final_blog = draft.rstrip() + "\n\n" + ending_clean
    else:
        # ── Strip writer closing tail ─────────────────────────────────────────
        # The writer sometimes writes a natural wrap-up at the end of the last
        # section even though the prompt says not to. We detect this by scanning
        # backward from the last paragraph and dropping any paragraphs that look
        # like a closing summary (short, no new claim, ends the arc).
        #
        # Heuristic: if the last 1-2 non-heading paragraphs are ≤40 words AND
        # they begin with a "closing signal" phrase, drop them too so the ending
        # generator has a clean insertion point.
        CLOSING_SIGNALS = (
            "when you ", "by letting ", "the pause ", "the fast ", "the next time ",
            "you first ", "now those ", "you may have ", "the data shows ",
            "sleep loss is ", "these figures ", "by ignoring ",
            "the takeaway ", "ultimately ", "in the end ", "what this means ",
            "so the next ", "protect ", "remember that ", "the lesson ",
        )

        cut_to = last_para_idx  # default: replace only the last paragraph
        for look_back in range(last_para_idx, max(last_para_idx - 3, -1), -1):
            block = paragraphs[look_back].strip()
            if not block or block.startswith("#"):
                continue
            words = block.split()
            is_short = len(words) <= 45
            starts_with_signal = any(block.lower().startswith(s) for s in CLOSING_SIGNALS)
            if is_short and starts_with_signal:
                cut_to = look_back  # extend the cut one paragraph further back
            else:
                break  # stop as soon as we hit a substantive paragraph

        body_parts = paragraphs[:cut_to]
        body       = "\n\n".join(body_parts).rstrip()
        new_final_blog = body + "\n\n" + ending_clean

    # Safety: replacement should never lose more than 25% of the blog's words.
    # We may strip 1-3 writer closing paragraphs, so the threshold is wider than before.
    before_words = len(draft.split())
    after_words  = len(new_final_blog.split())
    if after_words < before_words * 0.75:
        _log.warning(
            f"[ENDING] Replacement shrank blog too much "
            f"({before_words} → {after_words} words) — keeping original"
        )
        _tracker.node_end("ending", {"result": "safety revert — shrank too much"}, status="skipped")
        return {"final_blog": draft}

    _log.info(
        f"[ENDING] Last paragraph replaced | "
        f"before={before_words} after={after_words} words | "
        f"ending_words={len(ending_clean.split())}"
    )
    _tracker.node_end("ending", {
        "output_words_before":   before_words,
        "output_words_after":    after_words,
        "output_net_change":     after_words - before_words,
        "output_ending_preview": ending_clean[:300],
    })
    return {"final_blog": new_final_blog}


@_guarded
def node_write(state: BlogState) -> BlogState:
    import logging as _logging
    _log = _logging.getLogger("blog_agent")

    min_words = {"short": 500, "medium": 900, "long": 1800}
    threshold = min_words.get(state["length"], 900)

    research_data = state["research_data"]
    facts = state.get("facts", "")

    _tracker.node_start("write", {
        "input_hook":                 state.get("hook", "")[:200],
        "input_research_chars":       len(research_data) if research_data else 0,
        "input_research_capped_at":   "3500 chars in prompt",
        "input_plan_capped_at":       "2000 chars in prompt",
        "input_insights_capped_at":   "1200 chars in prompt",
        "input_narrative_capped_at":  "1800 chars in prompt",
        "input_memory_capped_at":     "800 chars in prompt",
        "word_target":                f"{threshold}+ words",
        "max_retries":                3,
    })

    # Guard: if research produced nothing (0 claims, empty dossier) the writer
    # has no grounding and will either hallucinate or produce a near-empty blog.
    # Inject an explicit instruction so the writer knows to draw on general
    # knowledge rather than a dossier — it stays honest and still produces a
    # full-length blog (this is the Hinduism/philosophy case).
    if not research_data or len(research_data.strip()) < 100:
        _log.warning(
            "[WRITE] Research dossier is empty or near-empty — "
            "writer will use general knowledge with explicit disclosure."
        )
        research_data = (
            "NOTE: Web research returned no structured claims for this topic. "
            "Draw on well-established general knowledge. "
            "Do NOT invent statistics or numbers — write without them. "
            "Be clear and confident about what is widely known; "
            "attribute nothing to a specific source unless you are certain."
        )
        # Also clear facts so citations node doesn't append a broken Sources block
        facts = facts or ""

    draft = ""
    for attempt in range(3):
        draft = write_blog(
            topic=state["topic"],
            audience=state["audience"],
            plan=state["plan"],
            research_data=research_data,
            memory=state["memory"],
            length=state["length"],
            gap=state.get("gap", ""),
            facts=facts if facts else research_data,
            hook=state.get("hook", ""),
            insights=state.get("insights", ""),
            registry=state.get("claim_registry"),
            narrative=state.get("narrative", ""),
        )
        word_count = len(draft.split())
        if word_count >= threshold:
            break
        _log.warning(
            f"[WRITE] Output too short ({word_count} words, need {threshold}), retrying ({attempt + 1}/3)"
        )

    # Hard-fail guard: if after 3 attempts the draft is still suspiciously short,
    # log it loudly but keep whatever we got — better than a crash.
    if len(draft.split()) < threshold * 0.5:
        _log.error(
            f"[WRITE] Draft still under 50% of target after 3 attempts "
            f"({len(draft.split())} words). Keeping best effort."
        )

    # Strip any leaked internal labels from the final draft
    # (hook generator REASON:, ending generator labels, etc.)
    import re as _re2

    # Line-level labels — entire line is a label artifact, delete the whole line
    line_label_patterns = [
        r'^TYPE\s+\d+\s*[—\-].*:.*$',
        r'^CHOSEN\s+HOOK\s*:.*$',
        r'^ENDING\s+[A-C]\s*[—\-].*:?\s*$',
        r'^CHOSEN\s+ENDING\s*:.*$',
        r'^FINAL\s+TEXT\s*:.*$',
        r'^---CHOSEN---.*$',
    ]
    for pat in line_label_patterns:
        draft = _re2.sub(pat, '', draft, flags=_re2.IGNORECASE | _re2.MULTILINE)

    # Inline label artifacts — these leak into paragraph text, strip just the label prefix
    # Handles: "REASON: ...", "**REASON:** ...", "REASON — ..." anywhere in a line
    inline_label_patterns = [
        # REASON: or **REASON:** at start of any line (with optional bold markdown)
        r'^\*{0,2}REASON\s*:{0,1}\*{0,2}\s*',
        # TYPE 1 — UNCOMFORTABLE TRUTH: inline variant
        r'^\*{0,2}TYPE\s+\d+\s*[—\-][^:]*:\*{0,2}\s*',
    ]
    for pat in inline_label_patterns:
        draft = _re2.sub(pat, '', draft, flags=_re2.IGNORECASE | _re2.MULTILINE)

    # Collapse multiple blank lines left by stripping
    draft = _re2.sub(r'\n{3,}', '\n\n', draft).strip()

    state["draft"] = draft
    state["final_blog"] = draft
    state["iteration"] = 0
    sections_found = [l.strip() for l in draft.split("\n") if l.strip().startswith("###")][:10]
    _tracker.node_end("write", {
        "output_word_count":      len(draft.split()),
        "output_word_target":     threshold,
        "output_passed_threshold": len(draft.split()) >= threshold,
        "output_sections":        sections_found,
        "output_draft_preview":   draft[:500],
    })
    return state

@_guarded
def node_sentence_integrity(state: BlogState) -> BlogState:
    """
    Sentence Integrity Scanner — pure Python regex, zero LLM cost.
    """
    import re as _re
    import logging as _logging
    _log = _logging.getLogger("blog_agent")

    _tracker.node_start("sentence_integrity", {
        "input_blog_words": len(state.get("final_blog","").split()),
        "note":             "pure Python regex — zero LLM cost",
        "checks":           "dangling starters + orphaned fragments (<4 words) + incomplete clause endings",
    })

    blog = state.get("final_blog", "")
    if not blog or not blog.strip():
        return state

    paragraphs = blog.split("\n\n")
    cleaned = []
    fixes = 0

    # Patterns that signal a broken/incomplete sentence
    DANGLING_STARTERS = _re.compile(
        r'^(When the|And the|But the|So the|For the|With the|If the)\s*$',
        _re.IGNORECASE
    )
    INCOMPLETE_ENDING = _re.compile(
        r'[,\-–—]$|,\s*$|\b(and|but|or|yet|so|because|that|which|who|when|if)\s*$',
        _re.IGNORECASE
    )
    SECTION_HEADING = _re.compile(r'^#{1,3}\s+')

    for i, para in enumerate(paragraphs):
        stripped = para.strip()

        # Skip headings and empty
        if not stripped or SECTION_HEADING.match(stripped):
            cleaned.append(para)
            continue

        # Check 1: dangling starter — merge with next paragraph if possible
        if DANGLING_STARTERS.match(stripped):
            if i + 1 < len(paragraphs):
                paragraphs[i + 1] = stripped + " " + paragraphs[i + 1].strip()
                fixes += 1
                _log.info(f"[INTEGRITY] Merged dangling starter: '{stripped[:40]}'")
            # Either way, don't add this fragment alone
            continue

        # Check 2: very short paragraph (under 4 words) that isn't a stylistic fragment
        # Stylistic fragments are allowed if they end with sentence-ending punctuation
        words = stripped.split()
        if len(words) < 4 and not stripped[-1] in '.?!' and not stripped.isupper():
            if i + 1 < len(paragraphs) and not SECTION_HEADING.match(paragraphs[i + 1].strip()):
                paragraphs[i + 1] = stripped + " " + paragraphs[i + 1].strip()
                fixes += 1
                _log.info(f"[INTEGRITY] Merged short fragment: '{stripped[:40]}'")
                continue

        # Check 3: paragraph ending mid-clause
        if INCOMPLETE_ENDING.search(stripped):
            if i + 1 < len(paragraphs) and not SECTION_HEADING.match(paragraphs[i + 1].strip()):
                paragraphs[i + 1] = stripped.rstrip(',—–-') + " " + paragraphs[i + 1].strip()
                fixes += 1
                _log.info(f"[INTEGRITY] Merged incomplete ending: '{stripped[-40:]}'")
                continue

        cleaned.append(para)

    if fixes > 0:
        result = "\n\n".join(cleaned)
        _log.info(f"[INTEGRITY] Fixed {fixes} sentence artifact(s)")
        _tracker.node_end("sentence_integrity", {
            "fixes_made": fixes,
            "result": f"fixed {fixes} artifacts",
            "words_out": len(result.split()),
        })
        return {**state, "final_blog": result}

    _tracker.node_end("sentence_integrity", {"fixes_made": 0, "result": "clean — no artifacts found"})
    return state


@_guarded
def node_audit_facts(state: BlogState) -> BlogState:
    """
    Strips hallucinated numbers — runs right after write, before critique.
    """
    import logging as _logging
    _log = _logging.getLogger("blog_agent")

    research_data = state["research_data"]

    _tracker.node_start("audit_facts", {
        "input_blog_words":    len(state.get("final_blog","").split()),
        "input_dossier_chars": len(state.get("research_data","").split()),
        "note":                "Python number scan first → LLM only for unverified numbers",
        "safety_guard":        "reverts if audit removes >20% of blog",
    })

    # If the dossier is the fallback stub injected by node_write, there are no
    # real verified facts to audit against — skip to avoid wiping the blog.
    FALLBACK_MARKER = "NOTE: Web research returned no structured claims"
    RAW_SNIPPET_MARKER = "── RAW SEARCH SNIPPETS"
    if (
        not research_data
        or FALLBACK_MARKER in research_data
        or RAW_SNIPPET_MARKER in research_data
        or len(research_data.strip()) < 150
    ):
        _log.warning(
            "[AUDIT] Skipping fact audit — dossier is a fallback stub, "
            "no verified facts to audit against."
        )
        _tracker.node_end("audit_facts", {"result": "skipped — fallback dossier, no verified facts"}, status="skipped")
        return state

    before_words = len(state["final_blog"].split())
    audited = audit_facts(state["final_blog"], research_data, state["topic"])
    after_words = len(audited.split())

    if after_words < before_words * 0.8:
        _log.warning(
            f"[AUDIT] Audit removed too much content ({before_words} → {after_words} words, "
            f"{100*(1-after_words/before_words):.0f}% loss) — reverting to pre-audit blog"
        )
        _tracker.node_end("audit_facts", {
            "result": f"REVERTED — over-pruned ({before_words}→{after_words} words)",
            "loss_percent": f"{100*(1-after_words/before_words):.0f}%",
        }, status="done")
        return state

    state["final_blog"] = audited
    _tracker.node_end("audit_facts", {
        "words_before": before_words,
        "words_after": after_words,
        "words_removed": before_words - after_words,
        "result": "audit passed",
    })
    return state

@_guarded
def node_forbidden_filter(state: BlogState) -> dict:
    """
    Phase 2 — Forbidden Pattern Filter.
    """
    import logging as _logging
    _log = _logging.getLogger("blog_agent")

    _tracker.node_start("forbidden_filter", {
        "input_blog_words":  len(state.get("final_blog","").split()),
        "patterns_checked":  "specific scores | chase targets | attributed quotes | named-event+scoreline",
        "severity_levels":   "hard → auto-rewritten | soft → flagged only",
        "safety_guard":      "reverts if filter removes >10% of blog",
    })

    registry = state.get("claim_registry")
    if not registry:
        _log.warning("[FILTER] No claim_registry in state — skipping forbidden filter")
        _tracker.node_end("forbidden_filter", {"result": "skipped — no claim registry"}, status="skipped")
        return {"filter_violations": []}

    # Skip on fallback dossiers
    research_data = state.get("research_data", "")
    if (
        not research_data
        or "NOTE: Web research returned no structured claims" in research_data
        or "── RAW SEARCH SNIPPETS" in research_data
    ):
        _log.warning("[FILTER] Fallback dossier — skipping forbidden filter")
        _tracker.node_end("forbidden_filter", {"result": "skipped — fallback dossier"}, status="skipped")
        return {"filter_violations": []}

    filtered_blog, violations = forbidden_pattern_filter(
        state["final_blog"], registry, state["topic"]
    )

    # Safety: never shrink blog more than 10%
    before_w = len(state["final_blog"].split())
    after_w  = len(filtered_blog.split())
    if after_w < before_w * 0.90:
        _log.warning(f"[FILTER] Over-pruned ({before_w}→{after_w}) — reverting")
        _tracker.node_end("forbidden_filter", {
            "result": f"REVERTED — over-pruned ({before_w}→{after_w} words)",
            "violations_found": len(violations),
        })
        return {"filter_violations": violations}

    hard_v = [v for v in violations if v.get("severity") == "hard"]
    soft_v = [v for v in violations if v.get("severity") == "soft"]
    _tracker.node_end("forbidden_filter", {
        "total_violations": len(violations),
        "hard_violations_rewritten": len(hard_v),
        "soft_violations_flagged": len(soft_v),
        "violation_details": [f"[{v.get('severity','?').upper()}] [{v.get('label','?')}] {v.get('sentence','')[:80]}" for v in violations[:5]],
        "words_before": before_w,
        "words_after": after_w,
    })
    return {"final_blog": filtered_blog, "filter_violations": violations}


@_guarded
def node_grounding_score(state: BlogState) -> dict:
    """
    Phase 3 — Grounding Score.
    """
    import logging as _logging
    _log = _logging.getLogger("blog_agent")

    _tracker.node_start("grounding_score", {
        "input_blog_words": len(state.get("final_blog","").split()),
        "threshold":        "60% — sections below get targeted LLM rewrite",
        "method":           "per-section: grounded_sentences / total_specific_sentences",
        "safety_guard":     "reverts if rewrite removes >20% of blog",
    })

    registry = state.get("claim_registry")
    if not registry:
        _log.warning("[GROUNDING] No claim_registry — skipping grounding score")
        _tracker.node_end("grounding_score", {"result": "skipped — no claim registry"}, status="skipped")
        return {"grounding_report": {}}

    research_data = state.get("research_data", "")
    if (
        not research_data
        or "NOTE: Web research returned no structured claims" in research_data
        or "── RAW SEARCH SNIPPETS" in research_data
    ):
        _log.warning("[GROUNDING] Fallback dossier — skipping grounding score")
        _tracker.node_end("grounding_score", {"result": "skipped — fallback dossier"}, status="skipped")
        return {"grounding_report": {}}

    scored_blog, report = grounding_score(
        state["final_blog"], registry, state["topic"]
    )

    before_w = len(state["final_blog"].split())
    after_w  = len(scored_blog.split())
    if after_w < before_w * 0.80:
        _log.warning(f"[GROUNDING] Over-pruned ({before_w}→{after_w}) — reverting")
        _tracker.node_end("grounding_score", {
            "result": f"REVERTED — over-pruned ({before_w}→{after_w} words)",
            "section_scores": report,
        })
        return {"grounding_report": report}

    sections_below = {k: v for k, v in report.items() if v < 0.6}
    sections_pass  = {k: v for k, v in report.items() if v >= 0.6}
    _tracker.node_end("grounding_score", {
        "sections_scored": len(report),
        "sections_passed": len(sections_pass),
        "sections_rewritten": len(sections_below),
        "section_scores": {k[:50]: f"{v:.0%}" for k, v in report.items()},
        "failed_sections": list(sections_below.keys())[:3],
        "words_before": before_w,
        "words_after": after_w,
    })
    return {"final_blog": scored_blog, "grounding_report": report}


@_guarded
def node_critique_rewrite(state: BlogState) -> BlogState:
    """Story Critic — diagnoses narrative gaps, not just surface quality."""
    _tracker.node_start("critic", {
        "input_blog_words":    len(state.get("final_blog","").split()),
        "input_iteration":     state.get("iteration", 0) + 1,
        "input_max_iterations": state.get("max_iterations", 1),
        "routing_logic":       "Pass:YES → score  |  Pass:NO → revision  |  Q5 CONTRADICTION → force revise  |  Q7 REPETITIVE → force revise",
    })
    critique = critique_and_rewrite(
        state["final_blog"], state["topic"], state["audience"],
        state.get("narrative", "")
    )
    import re as _re
    import logging as _logging

    # ── Extract PASS_RESULT via a tiny dedicated LLM call ────────────────────
    # The critic prompt is long — the LLM exhausts its output budget answering
    # Q1-Q7 and never reaches PASS_RESULT at the end. Solution: separate call,
    # zero temperature, single task, ~50 tokens. Much cheaper than a false revision.
    try:
        from agent import _invoke as _agent_invoke
        extraction_prompt = f"""You are reading a blog critique. Based on the critique below, decide if the blog passes or fails.

PASS = YES only if ALL of these are true:
- Q1 answer is YES (opening creates a contract)
- Q2 answer is SPINE (narrative spine exists)
- Q5 answer is NEW (ending delivers something new)
- Q7 answer is CLEAN (no repetition)
- At most ONE failure across Q3, Q4, Q6

PASS = NO if any of the above conditions are not met.

Critique:
{critique[:1500]}

Reply with exactly one line, nothing else:
PASS_RESULT: YES
or
PASS_RESULT: NO"""
        extraction_raw = _agent_invoke(extraction_prompt, temperature=0.0)
        pass_m = _re.search(r'PASS_RESULT:\s*(YES|NO)', extraction_raw, _re.IGNORECASE)
        pass_result = pass_m.group(1).upper() if pass_m else "NO"
        _logging.getLogger("blog_agent").info(
            f"[CRITIC] PASS_RESULT={pass_result} | "
            f"routing={'SCORE — no revision' if pass_result == 'YES' else 'TARGETED REVISION'} | "
            f"extraction={'success' if pass_m else 'fallback to NO'}"
        )
    except Exception as _e:
        _logging.getLogger("blog_agent").warning(f"[CRITIC] Extraction call failed: {_e} — defaulting to NO")
        pass_result = "NO"

    # Extract structured failures block for display
    sf_preview = ""
    if "STRUCTURED_FAILURES_BEGIN" in critique:
        sf_start = critique.index("STRUCTURED_FAILURES_BEGIN") + len("STRUCTURED_FAILURES_BEGIN")
        if "STRUCTURED_FAILURES_END" in critique:
            sf_end = critique.index("STRUCTURED_FAILURES_END")
            sf_preview = critique[sf_start:sf_end].strip()[:600]
        else:
            sf_preview = critique[sf_start:sf_start + 600].strip()
    else:
        # Fallback — extract Q1-Q7 answers from free-form critique
        q_lines = []
        for line in critique.split("\n"):
            line = line.strip()
            if line.startswith(("Q1:", "Q2:", "Q3:", "Q4", "Q5:", "Q6:", "Q7:", "PRIORITY_FIX:")):
                q_lines.append(line[:120])
        sf_preview = "\n".join(q_lines[:15]) if q_lines else "not found in output"

    state["critique"] = critique
    state["iteration"] = state.get("iteration", 0) + 1
    _tracker.node_end("critic", {
        "output_pass_result":          f"Pass: {pass_result}",
        "output_routing_decision":     "→ SCORE (no revision)" if pass_result == "YES" else "→ TARGETED REVISION",
        "output_structured_failures":  sf_preview or "not found in output",
        "output_critique_preview":     critique[:500],
    })
    return state

@_guarded
def node_targeted_revision(state: BlogState) -> BlogState:
    """Targeted Revision — fixes only issues flagged by the critic."""
    _tracker.node_start("targeted_revision", {
        "input_blog_words":  len(state.get("final_blog","").split()),
        "input_blog_capped": "head=5500 + tail=1500 chars passed to LLM",
        "note":              "rewrites ONLY sections flagged — passes everything else unchanged",
    })
    words_before = len(state["final_blog"].split())
    state["final_blog"] = targeted_revision(
        state["final_blog"], state["critique"], state["topic"], state["audience"]
    )
    words_after = len(state["final_blog"].split())
    _tracker.node_end("targeted_revision", {
        "output_words_before":  words_before,
        "output_words_after":   words_after,
        "output_net_change":    words_after - words_before,
        "output_blog_preview":  state["final_blog"][:400],
    })
    return state

@_guarded
def node_post_revision_check(state: BlogState) -> BlogState:
    """
    Post-Revision Safety Check — pure Python, zero LLM call.
    """
    import re as _re
    import logging as _logging
    _log = _logging.getLogger("blog_agent")

    _tracker.node_start("post_revision_check", {
        "input_revised_words":  len(state.get("final_blog","").split()),
        "input_draft_words":    len(state.get("draft","").split()),
        "checks": "word threshold | 25% content loss guard | strip critic blocks | strip CLAIM-IDs | strip REASON: prefixes",
    })

    min_words = {"short": 500, "medium": 900, "long": 1800}
    threshold = min_words.get(state["length"], 900)

    revised_words = len(state["final_blog"].split())
    draft_words = len(state["draft"].split())

    if revised_words < threshold:
        _log.warning(
            f"[POST-REVISION] Revised blog too short ({revised_words} words, "
            f"need {threshold}) — falling back to original draft ({draft_words} words)"
        )
        state["final_blog"] = state["draft"]
    elif revised_words < draft_words * 0.75:
        # Revision lost more than 25% of content — treat as truncation, revert
        _log.warning(
            f"[POST-REVISION] Revision lost too much content "
            f"({draft_words} → {revised_words} words) — falling back to original draft"
        )
        state["final_blog"] = state["draft"]
    else:
        _log.info(f"[POST-REVISION] Revision passed check ({revised_words} words)")

    # ── Strip embedded critic output from final_blog ──────────────────────────
    # If the LLM returned the critique/score block instead of (or appended to)
    # the blog, strip everything from the first "DIMENSION" or "Overall Score:"
    # or "Overall Verdict" line onward, then re-check length.
    blog = state["final_blog"]
    critic_markers = [
        r'^DIMENSION\s+\d+', r'^Overall\s+(Score|Verdict)\s*[:\-]',
        r'^Pass\s*[:\-]', r'^Priority\s+Fix\s*[:\-]',
        r'^Blog Score\s*:', r'^## Blog Score',
    ]
    for marker in critic_markers:
        m = _re.search(marker, blog, _re.IGNORECASE | _re.MULTILINE)
        if m:
            truncated = blog[:m.start()].rstrip()
            if len(truncated.split()) >= threshold * 0.5:
                _log.warning(
                    f"[POST-REVISION] Stripped embedded critic block at pos {m.start()} "
                    f"(marker: {marker!r})"
                )
                state["final_blog"] = truncated
            break

    # ── Strip CLAIM-XXX citation labels from reader-facing blog ───────────────
    # Strategy: two-pass approach.
    # Pass 1 — strip entire bracketed groups that contain only CLAIM-IDs:
    #   (CLAIM-001)  (CLAIM-001; CLAIM-002)  (CLAIM-001, CLAIM-002; CLAIM-003)
    #   [CLAIM-001]  [CLAIM-001; CLAIM-002]
    state["final_blog"] = _re.sub(
        r'[\(\[]\s*CLAIM-\d{3}(?:\s*[;,]\s*CLAIM-\d{3})*\s*[\)\]]',
        '',
        state["final_blog"],
        flags=_re.IGNORECASE
    )
    # Pass 2 — strip any bare CLAIM-XXX tokens that weren't inside brackets
    # Handles both regular hyphen and Unicode typographic hyphens used by LLMs
    state["final_blog"] = _re.sub(
        r'\bCLAIM[\-\u2011\u2010\u2012\u2013]\d{3}\b',
        '',
        state["final_blog"],
        flags=_re.IGNORECASE
    )
    # Clean up orphaned punctuation left by removal: "; ;" "( )" ", ,"
    state["final_blog"] = _re.sub(r'\(\s*\)', '', state["final_blog"])
    state["final_blog"] = _re.sub(r'\[\s*\]', '', state["final_blog"])
    # Clean up double spaces and space-before-punctuation artifacts
    state["final_blog"] = _re.sub(r'  +', ' ', state["final_blog"])
    state["final_blog"] = _re.sub(r' +([.,;:!?)])', r'\1', state["final_blog"])
    # Clean up orphaned semicolons/commas left mid-sentence: "text ; more" → "text more"
    state["final_blog"] = _re.sub(r'\s*[;,]\s*([;,])', r'\1', state["final_blog"])
    state["final_blog"] = _re.sub(r'\(\s*[;,]\s*\)', '', state["final_blog"])

    # ── Strip any REASON: / **REASON:** labels that survived to final_blog ────
    # These leak from the hook generator when it includes its selection rationale
    # in the opening paragraph. Strip the prefix, keep the sentence that follows.
    state["final_blog"] = _re.sub(
        r'^\*{0,2}REASON\s*:{0,1}\*{0,2}\s*',
        '',
        state["final_blog"],
        flags=_re.IGNORECASE | _re.MULTILINE
    )

    _tracker.node_end("post_revision_check", {
        "output_final_words":   len(state["final_blog"].split()),
        "output_result":        "passed all safety checks",
        "output_blog_preview":  state["final_blog"][:300],
    })
    return state

@_guarded
def node_score(state: BlogState) -> BlogState:
    _tracker.node_start("score", {
        "input_blog_words": len(state.get("final_blog","").split()),
        "note":             "rubric scorer: YES=9.0 PARTIAL=7.0 NO=5.0 → average = overall score",
    })
    seo = generate_seo(state["topic"], state["final_blog"])
    state["seo"] = seo
    state["scores"] = score_blog(state["final_blog"], state["topic"], seo)
    _tracker.node_end("score", {
        "output_overall_score":  state["scores"].get("Overall Score", "N/A"),
        "output_verdict":        state["scores"].get("Verdict", "")[:200],
        "output_seo_title":      seo.get("Meta Title", "")[:80],
        "output_seo_keyword":    seo.get("Focus Keyword", ""),
        "output_read_time":      seo.get("Estimated Read Time", ""),
        "output_all_scores":     {k: v for k, v in state["scores"].items() if k.lower() not in ("verdict",)},
    })
    return state

@_guarded
def node_fix_cliches(state: BlogState) -> BlogState:
    _tracker.node_start("fix_cliches", {
        "input_blog_words":  len(state.get("final_blog","").split()),
        "note":              "scans 50+ banned phrases — LLM called ONLY if clichés found (zero cost if clean)",
    })
    blog_before = state["final_blog"]
    state["final_blog"] = fix_cliches(state["final_blog"], state["topic"])
    changed = blog_before != state["final_blog"]
    _tracker.node_end("fix_cliches", {
        "output_cliches_fixed":  changed,
        "output_result":         "clichés found and replaced" if changed else "clean — no clichés (zero LLM cost)",
        "output_words":          len(state["final_blog"].split()),
    })
    return state

@_guarded
def node_citations(state: BlogState) -> dict[str, str]:
    import logging as _logging
    _log = _logging.getLogger("blog_agent")

    _tracker.node_start("citations", {
        "input_blog_words":  len(state.get("final_blog","").split()),
        "input_facts_lines": len(state.get("facts","").splitlines()),
        "note":              "programmatic — no LLM call. parses raw_facts URLs, adds inline [N] markers",
    })

    original = state["final_blog"]
    facts = state.get("facts", "")

    try:
        result = generate_citations(
            original, facts, state["topic"], facts
        )
    except Exception as e:
        _log.error(f"[CITATIONS] generate_citations raised: {e} — keeping original blog")
        result = original

    # Safety: if citations somehow returned an empty/shorter-than-half string,
    # something went wrong — keep the original blog body intact.
    if not result or len(result.strip()) < len(original.strip()) * 0.5:
        _log.warning(
            "[CITATIONS] Result suspiciously short after citations — reverting to original"
        )
        _tracker.node_end("citations", {"result": "REVERTED — output too short"})
        result = original

    _tracker.node_end("citations", {
        "output_result":       "citations added",
        "output_words":        len(result.split()),
        "output_sources_count": result.count("http") if result else 0,
    })
    return {"final_blog": result}

@_guarded
def node_extras(state: BlogState) -> dict[str, object]:
    _tracker.node_start("extras", {
        "input_blog_words": len(state.get("final_blog","").split()),
        "generates":        "TL;DR (3 bullets) + pull quote + key takeaway",
    })
    result = generate_extras(state["final_blog"], state["topic"], state.get("facts", ""))
    tldr = result.get("tldr", []) if result else []
    _tracker.node_end("extras", {
        "output_tldr_bullets":  tldr,
        "output_pull_quote":    str(result.get("pull_quote", ""))[:200] if result else "",
        "output_key_takeaway":  str(result.get("key_takeaway", ""))[:200] if result else "",
    })
    return {"extras": result}

@_guarded
def node_final_cleanup(state: BlogState) -> BlogState:
    """
    Final Cleanup — runs LAST, after citations and extras.
    """
    import re as _re
    import logging as _logging
    _log = _logging.getLogger("blog_agent")

    _tracker.node_start("final_cleanup", {
        "input_blog_words": len(state.get("final_blog","").split()),
        "strips":           "CLAIM-XXX labels + REASON: prefixes + empty brackets + double spaces",
        "note":             "pure Python regex — zero LLM cost — runs LAST",
    })

    blog = state.get("final_blog", "")
    if not blog:
        return state

    before = blog

    # Pass 1 — bracketed groups: (CLAIM-001) (CLAIM-001; CLAIM-002) [CLAIM-001]
    blog = _re.sub(
        r'[\(\[]\s*CLAIM-\d{3}(?:\s*[;,]\s*CLAIM-\d{3})*\s*[\)\]]',
        '',
        blog,
        flags=_re.IGNORECASE
    )
    # Pass 2 — any bare CLAIM-XXX token remaining (handles both regular and typographic hyphens)
    blog = _re.sub(r'\bCLAIM[\-\u2011\u2010\u2012\u2013]\d{3}\b', '', blog, flags=_re.IGNORECASE)

    # Pass 3 — REASON: / **REASON:** prefix on any line
    blog = _re.sub(
        r'^\*{0,2}REASON\s*:?\*{0,2}\s*',
        '',
        blog,
        flags=_re.IGNORECASE | _re.MULTILINE
    )

    # Cleanup artifacts left by stripping
    blog = _re.sub(r'\(\s*\)', '', blog)
    blog = _re.sub(r'\[\s*\]', '', blog)
    blog = _re.sub(r'  +', ' ', blog)
    blog = _re.sub(r' +([.,;:!?])', r'\1', blog)
    blog = _re.sub(r'\n{3,}', '\n\n', blog)
    blog = blog.strip()

    if blog != before:
        _log.info("[FINAL_CLEANUP] Stripped residual internal labels from final_blog")

    state["final_blog"] = blog
    _tracker.node_end("final_cleanup", {
        "output_labels_stripped": blog != before,
        "output_result":          "stripped residual CLAIM-IDs and labels" if blog != before else "clean — nothing to strip",
        "output_final_words":     len(blog.split()),
    })
    return state


@_guarded
def node_save_memory(state: BlogState) -> BlogState:
    _tracker.node_start("save_memory", {
        "input_topic":  state["topic"],
        "input_method": "all-MiniLM-L6-v2 → 384-dim vector → ChromaDB",
        "note":         "DISABLED in production via DISABLE_MEMORY=true (Render OOM fix)",
    })
    store_memory(state["topic"])
    store_memory(state["final_blog"])
    _tracker.node_end("save_memory", {
        "output_stored":  ["topic vector", "final_blog vector"],
        "output_result":  "saved to ChromaDB" if os.getenv("DISABLE_MEMORY","false").lower() != "true" else "skipped — DISABLE_MEMORY=true",
    })
    return state


# ── Conditional edge: revision loop ─────────────────────────────────────────

def quality_router(state: BlogState) -> str:
    """
    Quality Router — pure Python, zero LLM call.
    Reads the Story Critic output to decide: pass or targeted revision.
    Max 1 revision pass to keep latency low.

    New story critic format: Pass: YES or NO
    Old rubric format fallback: scores.
    """
    import re as _re
    critique = state.get("critique", "")
    iteration = state.get("iteration", 0)
    max_iter = state.get("max_iterations", 1)

    if iteration >= max_iter:
        return "done"

    # Story critic format: "Pass: YES" or "Pass: NO"
    pass_match = _re.search(r'\bpass\s*[:\-]\s*(yes|no)\b', critique, _re.IGNORECASE)
    if pass_match:
        return "done" if pass_match.group(1).lower() == "yes" else "revise"

    # Q5 CONTRADICTION is always a forced revision regardless of overall Pass verdict
    if _re.search(r'\bQ5\b.*\bCONTRADICTION\b', critique, _re.IGNORECASE):
        return "revise"

    # Q7 REPETITIVE is always a forced revision — repeated content is a structural failure
    if _re.search(r'\bQ7\b.*\bREPETITIVE\b', critique, _re.IGNORECASE):
        return "revise"

    # Fallback: old score format
    scores = _re.findall(r'score:\s*(\d+)/10', critique, _re.IGNORECASE)
    if scores:
        low_scores = [int(s) for s in scores if int(s) < 7]
        return "revise" if low_scores else "done"

    return "done"


# ── Build graph ───────────────────────────────────────────────────────────────

def build_graph():
    g = StateGraph(BlogState)

    g.add_node("planner",               node_plan)
    g.add_node("competitor_gap",         node_competitor_gap)
    g.add_node("research",               node_research)
    g.add_node("retrieve_memory",        node_retrieve_memory)
    g.add_node("insights",               node_insights)
    g.add_node("hook",                   node_hook)
    g.add_node("narrative_architect",    node_narrative_architect)
    g.add_node("write",                  node_write)
    g.add_node("sentence_integrity",     node_sentence_integrity)
    g.add_node("audit_facts",            node_audit_facts)
    g.add_node("forbidden_filter",       node_forbidden_filter)
    g.add_node("grounding_score",        node_grounding_score)
    g.add_node("ending",                 node_ending)
    g.add_node("critic",                 node_critique_rewrite)
    g.add_node("targeted_revision",      node_targeted_revision)
    g.add_node("post_revision_check",    node_post_revision_check)
    g.add_node("score",                  node_score)
    g.add_node("fix_cliches",            node_fix_cliches)
    g.add_node("citations",              node_citations)
    g.add_node("extras",                 node_extras)
    g.add_node("final_cleanup",          node_final_cleanup)  # Last pass — strips any remaining internal labels
    g.add_node("save_memory",            node_save_memory)

    g.set_entry_point("planner")

    # Plan → gap → research → memory
    g.add_edge("planner",          "competitor_gap")
    g.add_edge("competitor_gap",   "research")
    g.add_edge("research",         "retrieve_memory")

    # After memory: insights runs first (narrative architect needs it)
    g.add_edge("retrieve_memory",  "insights")

    # Insights complete → Narrative Architect designs the story shape
    g.add_edge("insights", "narrative_architect")

    # Narrative Architect complete → Hook generator runs with the full story blueprint
    # Hook now knows the arc, the spine, and the emotional contract before writing
    # the first sentence — so the opening is the first beat of the story, not a
    # standalone attention-grabber that may drift from the arc.
    g.add_edge("narrative_architect", "hook")

    # Hook complete → Write (writer has hook + narrative blueprint)
    g.add_edge("hook", "write")

    g.add_edge("write",             "sentence_integrity")
    g.add_edge("sentence_integrity", "audit_facts")
    # After audit: forbidden filter blocks ungrounded specific claims (Phase 2)
    g.add_edge("audit_facts",      "forbidden_filter")
    # After filter: grounding score rewrites low-scoring sections (Phase 3)
    g.add_edge("forbidden_filter", "grounding_score")
    # After grounding: ending generator sharpens the closing paragraph
    g.add_edge("grounding_score",  "ending")
    g.add_edge("ending",           "critic")

    # Quality Router — pure Python, zero LLM
    g.add_conditional_edges(
        "critic",
        quality_router,
        {
            "revise": "targeted_revision",
            "done":   "score",
        }
    )

    # After targeted revision — safety check, then score
    g.add_edge("targeted_revision",   "post_revision_check")
    g.add_edge("post_revision_check", "score")

    g.add_edge("score",            "fix_cliches")
    g.add_edge("fix_cliches",      "citations")
    g.add_edge("fix_cliches",      "extras")
    g.add_edge(["citations", "extras"], "final_cleanup")
    g.add_edge("final_cleanup",    "save_memory")
    g.add_edge("save_memory",      END)

    return g.compile()


# ── Public entry point ────────────────────────────────────────────────────────

blog_graph = build_graph()


def run_blog_pipeline(topic: str, audience: str, length: str = "medium") -> dict:
    global _tracker
    _tracker = PipelineTracker()  # fresh tracker for every run
    reset_pipeline()  # clear any previous cancel state before starting

    initial_state: BlogState = {
        "topic":            topic,
        "audience":         audience,
        "length":           length,
        "plan":             "",
        "gap":              "",
        "research_data":    "",
        "facts":            "",
        "memory":           "",
        "claim_registry":   None,
        "insights":         "",
        "hook":             "",
        "narrative":        "",
        "draft":            "",
        "critique":         "",
        "final_blog":       "",
        "seo":              {},
        "extras":           {},
        "scores":           {},
        "filter_violations": [],
        "grounding_report": {},
        "iteration":        0,
        "max_iterations":   1,
    }

    try:
        result = blog_graph.invoke(initial_state)
    except Exception:
        cancel_pipeline()  # ensure flag is set so any background work stops
        raise

    output = {
        # core
        "topic":            result["topic"],
        "audience":         result["audience"],
        "length":           result["length"],
        # pre-write
        "plan":             result.get("plan", ""),
        "gap":              result.get("gap", ""),
        "research_data":    result.get("research_data", ""),
        "facts":            result.get("facts", ""),
        "memory":           result.get("memory", ""),
        "claim_registry":   result.get("claim_registry"),
        "insights":         result.get("insights", ""),
        "narrative":        result.get("narrative", ""),
        "hook":             result.get("hook", ""),
        # write + post-write
        "draft":            result.get("draft", ""),
        "critique":         result.get("critique", ""),
        "final_blog":       result.get("final_blog", ""),
        # quality
        "filter_violations": result.get("filter_violations", []),
        "grounding_report":  result.get("grounding_report", {}),
        # output
        "extras":           result.get("extras", {}),
        "seo":              result.get("seo", {}),
        "scores":           result.get("scores", {}),
    }

    # Generate visual HTML report automatically after every run
    try:
        _tracker.generate_report(result)
    except Exception as e:
        import logging as _logging
        _logging.getLogger("blog_agent").warning(f"[REPORTER] Failed to generate report: {e}")

    return output
