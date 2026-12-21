# Prompt Registry — Blog Agent

Every prompt used in the pipeline is versioned here.
When you change a prompt: bump the version, update this file, run eval_writer.py to compare.
Never edit a prompt in-place without creating a new version file first.

---

## Active Versions

| Prompt | Active Version | File | Used In |
|---|---|---|---|
| Shared Writing Rules | v3 | shared_writing_rules_v3.txt | write_blog, targeted_revision |

---

## Version History

### shared_writing_rules

| Version | Date | Why Changed |
|---|---|---|
| v1 | 2026-10-01 | Initial — 6 rules fighting core AI patterns (double-tap, throat-clearing, etc.) |
| v2 | 2026-12-15 | Added 4 rules after user feedback — simple English, one metaphor per section, flow, no cinematic generalizations |
| v3 | 2026-12-21 | Added 2 rules fixing sentence-level complexity — ONE IDEA PER SENTENCE + EARN THE DECORATION. Root cause: LLM loads every sentence with multiple ideas and decoration. v2 said "simple English" but didn't tell the LLM HOW. v3 gives the exact mechanism. |

---

## How to change a prompt

1. Copy the current active version file to a new version file
   e.g. `shared_writing_rules_v2.txt` → `shared_writing_rules_v3.txt`
2. Edit the new file
3. Update the header — version number, created date, why changed, what changed from previous
4. Run `eval_writer.py` on both versions with the fixed eval dataset
5. Compare results — if v3 is better, update REGISTRY.md to point to v3
6. If v3 is worse — revert to v2, document why in the v3 file header

---

## Eval dataset

Fixed topics used for every prompt comparison:
See `eval/eval_dataset.json` (not yet created — next step)

Topics:
1. MS Dhoni finishing technique (sports)
2. Why Indian startups fail (business/analytical)
3. Philosophy of Stoicism (educational/philosophical)
4. How Python became the language of AI (technical)
5. Why remote work is making people lonelier (opinion)

Same 5 topics every time. That's the baseline.
