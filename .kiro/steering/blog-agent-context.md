# Blog Agent — Session Context

## What This Project Is

Blog Agent is a production-deployed autonomous blog writing system.

- **Frontend:** blog-agent-rho.vercel.app
- **API:** blog-agent-699e.onrender.com
- **GitHub:** github.com/Sujal-Kandi/Blog_Agent
- **Stack:** LangGraph, FastAPI, Groq (openai/gpt-oss-120b), Tavily, ChromaDB, LangSmith, Sentry
- **130+ commits**

---

## Pipeline — 22 Nodes in Order

Planner → Competitor Gap → Research → Memory → Insights → Narrative Architect → Hook → Write → Sentence Integrity → Audit Facts → Forbidden Filter → Grounding Score → Ending → Critic → Quality Router (conditional) → Targeted Revision → Post Revision Check → Score → Fix Clichés → Citations + Extras (parallel) → Final Cleanup → Save Memory

---

## Key Architecture

**ClaimRegistry** — every verified fact gets a unique ID (CLAIM-001) during research. Writer cites by ID. Regex scanner catches ungrounded numbers after writing.

**6-Phase Research Engine** — LLM queries → parallel Tavily search → source ranking → semantic chunking → Pydantic claim extraction → cross-source verification.

**3-Layer Fact Checking** — Forbidden Pattern Filter (regex) → Grounding Score (per-section) → Critique Loop.

**Token logging** — every LLM call logs prompt tokens, response tokens, headroom vs 8000 limit. Caller name on every `_invoke()` call.

**pipeline_reporter.py** — local dev tool, generates HTML report after every run. Optional import — Render runs without it via stub class.

---

## Real Numbers From Logs (December 2026)

- Pipeline duration: 270-360 seconds (short blogs)
- Total tokens per run: ~35,000-37,000 estimated
- audit_facts: 5,821 prompt tokens — biggest node, confirmed 413 source on rich topics
- Quality score: 7.4-9.0/10 depending on topic and research quality
- LLM calls per run: 18-20 typical

---

## What Was Fixed (December 2026 Session)

### Fixed ✅
1. **Critic UNKNOWN** — was happening 100% of runs. Fixed with dedicated extraction LLM call after critique. `extraction=success` confirmed in logs.
2. **STRUCTURED_FAILURES block missing** — LLM wrote BEGIN but not END. Fixed with lenient extraction — take first 1000 chars after BEGIN if END missing.
3. **Hook label leak** — `CHOSEN HOOK:**` prefix going into writer. Fixed by stripping markdown bold before returning.
4. **Ending topic type regex** — was defaulting to "general" every run. Fixed with 3-pattern regex handling table, bold, and plain formats.
5. **Input Validation V2** — 37/52 → 53/56 = 94.6%. Normalization layer, Cyrillic map, two-tier injection, REVIEW state, alpha words check, human messages.
6. **Frontend** — inline field errors, no alert() popups, favicon, timer, dynamic progress heading, autocomplete disabled, resetForm fixed.
7. **pipeline_reporter import** — made optional so Render deploy doesn't fail.
8. **Token logging** — all 18 LLM calls instrumented with caller name and token estimates.

### Still Open ❌
1. **audit_facts token cap** — 5,821 tokens, 2,179 headroom. Intermittent 413 on rich topics (MS Dhoni, Virat Kohli). Root cause: dossier not capped before audit.
2. **Dossier size cap** — no hard cap anywhere in research pipeline. Rich topics produce 20,000+ char dossiers.
3. **Plan 2000 char cap** — writer builds 3-4 sections instead of 6-7. `plan_input = plan[:2_000]` cuts section contracts.
4. **Grounding score domain bias** — scores 0% on non-cricket units. Rewrites correct content.
5. **Rate limiting** — no protection against API hammering.

---

## Input Validation V2 — Current State

**api.py has full V2 validation:**
- `_normalize()` — NFKC, zero-width strip, hyphen/underscore→space, Cyrillic map
- Two-tier injection: STRICT (always block) + CONTEXTUAL (safe follow-words)
- Non-Latin script detection — skips gibberish check for Hindi/Japanese
- REVIEW state — returns 422 with `{"status": "review", ...}` for ambiguous inputs
- Alpha words check — blocks `abc123 def456 ghi789`
- Human rejection messages — warm, with examples, no jargon
- `eval_validation.py` — 56 test cases + 16 message quality tests, scores 94.6%

---

## Prompt Versioning System

**`prompts/` folder exists with:**
- `shared_writing_rules_v1.txt` — original 6 rules with full reasoning headers
- `shared_writing_rules_v2.txt` — 4 new rules: simple English, one metaphor/section, flow, no cinematic generalizations
- `REGISTRY.md` — active versions, version history, eval protocol

**v2 added because:** user reviewed MS Dhoni PDF blog and found stacked metaphors and unnecessarily complicated English. Root cause: LLM defaults to complex = impressive. v2 fights this explicitly.

**Eval suite planned:** 5 fixed topics, 8 metrics (readability, avg sentence length, cliché count, section count, word count, double-tap rate, quality score, metaphor density). Not yet built — `eval/eval_dataset.json` and `eval_writer.py` are next steps.

---

## Critic Node — Current State

- **PASS_RESULT extraction:** dedicated tiny LLM call after critique, zero temperature, 50 tokens. `extraction=success` in logs.
- **STRUCTURED_FAILURES:** lenient extraction — works even when END marker missing.
- **Targeted revision:** receives Q1/Q3 failures correctly and applies surgical fixes.
- **Score after revision:** 7.4-9.0/10 depending on topic.

---

## Three New Projects Planned

1. **FinPay RAG** — subscription billing customer support, 3 versions (naive/better/production), hallucination benchmarks with Anchor
2. **Hinglish Fintech Support** — fine-tuned model for Indian fintech support queries, intent + frustration detection, benchmark vs GPT-4
3. **Radar** — weekly competitive intelligence monitor, hiring signals + pricing changes + App Store sentiment, verified with Anchor

---

## Personal Context (December 2026)

- GitHub: github.com/Sujal-Kandi
- LinkedIn: 1,072 followers
- Target: AI Application Engineer at Series A/B Indian startups
- Daily non-negotiables: 2 cold messages + 3 portal applications
- Resume.html is open and needs updating with December session work
