"""
eval_writer.py — Writing quality evaluator for Blog Agent prompts.

Usage:
    python eval/eval_writer.py --version v1
    python eval/eval_writer.py --version v2
    python eval/eval_writer.py --compare v1 v2

What it does:
    Runs the pipeline on 5 fixed topics.
    Scores each output on 6 deterministic metrics.
    Saves results to eval/results_<version>.json.
    --compare diffs two result files side by side.

Metrics (all deterministic — no LLM needed):
    1. readability_score     — Flesch Reading Ease. Higher = simpler. Target >55.
    2. avg_sentence_length   — Words per sentence. Target <20.
    3. cliche_count          — Matches against pipeline cliche list. Target <3.
    4. section_count         — Number of ### headings. Target 4-6 for short.
    5. word_count            — Total words. Target 600-800 for short.
    6. double_tap_rate       — % consecutive sentence pairs with high overlap. Target <0.10.

Why these 6:
    - All deterministic. Same input = same score every time.
    - Each one maps directly to a writing rule in the prompt.
    - No LLM judging its own output (that's not a measurement, that's circular).
    - Together they tell you: is the writing simpler, cleaner, less repetitive?

Install:
    pip install textstat
"""

import json
import sys
import os
import re
import time
import argparse
from pathlib import Path

# Add parent directory to path so we can import agent/graph
sys.path.insert(0, str(Path(__file__).parent.parent))

try:
    import textstat
    TEXTSTAT_AVAILABLE = True
except ImportError:
    TEXTSTAT_AVAILABLE = False
    print("WARNING: textstat not installed. Run: pip install textstat")
    print("Readability score will be skipped.\n")


# ── Cliche list (from agent.py CLICHES) ──────────────────────────────────────
CLICHES = [
    "you can't have your cake and eat it too",
    "wake up and smell the coffee",
    "at the end of the day",
    "journey not a destination",
    "game changer", "game-changer",
    "revolutionize", "in today's world",
    "in today's fast-paced", "have you ever wondered",
    "the future is now", "think outside the box",
    "at the forefront", "it's worth noting",
    "it is worth noting", "needless to say",
    "in conclusion", "to summarize",
    "in summary", "the bottom line is",
    "when it comes to", "in the world of",
    "in the age of", "more than ever",
    "now more than ever", "it goes without saying",
    "last but not least", "the fact of the matter",
    "at this point in time", "going forward",
    "moving forward", "touch base",
    "leverage", "utilize", "synergy",
    "paradigm shift", "deep dive",
    "circle back", "bandwidth",
    "low-hanging fruit", "move the needle",
    "think outside the box", "boils down to",
]


# ── Scoring functions ─────────────────────────────────────────────────────────

def score_readability(text: str) -> float:
    """
    Flesch Reading Ease score.
    0-30 = very difficult (academic papers)
    30-50 = difficult
    50-60 = fairly difficult
    60-70 = standard (target zone)
    70-80 = fairly easy
    80-90 = easy
    90-100 = very easy

    Target for a good blog: >55
    v1 blogs felt complex — expected score 40-50.
    v2 should push toward 55-65 with simple English rule.
    """
    if not TEXTSTAT_AVAILABLE:
        return -1.0
    return round(textstat.flesch_reading_ease(text), 1)


def score_avg_sentence_length(text: str) -> float:
    """
    Average words per sentence.
    Good blog target: 15-20 words.
    Above 25 = complex, dense, academic.
    Below 10 = too choppy (unless intentional short punches).

    Directly measures Rule 4 (RHYTHM) and Rule 7 (SIMPLE ENGLISH).
    """
    sentences = re.split(r'[.!?]+', text)
    sentences = [s.strip() for s in sentences if len(s.strip()) > 5]
    if not sentences:
        return 0.0
    lengths = [len(s.split()) for s in sentences]
    return round(sum(lengths) / len(lengths), 1)


def score_cliche_count(text: str) -> int:
    """
    Count cliche matches from the pipeline's cliche list.
    Target: <3 per blog.
    Lower = writer producing cleaner output before fix_cliches node runs.
    This measures how much work fix_cliches has to do — lower is better.
    """
    text_lower = text.lower()
    count = 0
    for cliche in CLICHES:
        if cliche.lower() in text_lower:
            count += 1
    return count


def score_section_count(text: str) -> int:
    """
    Count ### headings in the blog.
    Short blog target: 4-6 sections.
    Less than 3 = writer didn't follow the plan structure.
    More than 8 = blog is choppy, too fragmented.
    """
    return len(re.findall(r'^###\s+.+', text, re.MULTILINE))


def score_word_count(text: str) -> int:
    """
    Total word count.
    Short blog target: 600-800 words.
    Simple count — no judgment, just verification.
    """
    # Remove markdown headings and metadata
    clean = re.sub(r'^#+\s+.*$', '', text, flags=re.MULTILINE)
    clean = re.sub(r'\*\*.*?\*\*', '', clean)
    return len(clean.split())


def score_double_tap_rate(text: str) -> float:
    """
    Percentage of consecutive sentence pairs that restate the same idea.

    Method: compare consecutive sentences using word overlap (Jaccard similarity).
    If overlap > 0.5 — same words, same idea, double-tap.

    This is simpler than sentence-transformers (no model needed) but catches
    the most obvious double-taps — sentences that share most of their words.

    Target: <0.10 (less than 10% of sentence pairs are double-taps).
    Rule 1 (NO DOUBLE-TAP) should push this down in v2.
    """
    sentences = re.split(r'[.!?]+', text)
    sentences = [s.strip().lower() for s in sentences if len(s.strip()) > 10]

    if len(sentences) < 2:
        return 0.0

    double_taps = 0
    pairs = 0

    for i in range(len(sentences) - 1):
        words_a = set(sentences[i].split()) - {'the', 'a', 'an', 'and', 'or', 'but', 'in', 'on', 'at', 'to', 'for', 'of', 'with', 'is', 'are', 'was', 'were', 'it', 'this', 'that'}
        words_b = set(sentences[i+1].split()) - {'the', 'a', 'an', 'and', 'or', 'but', 'in', 'on', 'at', 'to', 'for', 'of', 'with', 'is', 'are', 'was', 'were', 'it', 'this', 'that'}

        if not words_a or not words_b:
            continue

        intersection = words_a & words_b
        union = words_a | words_b
        jaccard = len(intersection) / len(union) if union else 0

        if jaccard > 0.5:
            double_taps += 1
        pairs += 1

    return round(double_taps / pairs, 3) if pairs > 0 else 0.0


def score_blog(blog: str, topic_type: str) -> dict:
    """Run all 6 metrics on a blog and return the scores."""
    return {
        "readability_score":    score_readability(blog),
        "avg_sentence_length":  score_avg_sentence_length(blog),
        "cliche_count":         score_cliche_count(blog),
        "section_count":        score_section_count(blog),
        "word_count":           score_word_count(blog),
        "double_tap_rate":      score_double_tap_rate(blog),
    }


def grade_scores(scores: dict, length: str = "short") -> dict:
    """
    Pass/fail each metric against targets.
    Returns grade dict with PASS/FAIL per metric.
    """
    targets = {
        "readability_score":   (">=", 55),
        "avg_sentence_length": ("<=", 20),
        "cliche_count":        ("<=", 3),
        "section_count":       ("between", 4, 6) if length == "short" else ("between", 6, 10),
        "word_count":          ("between", 600, 800) if length == "short" else ("between", 1000, 1500),
        "double_tap_rate":     ("<=", 0.10),
    }

    grades = {}
    for metric, rule in targets.items():
        val = scores.get(metric, -1)
        if val == -1:
            grades[metric] = "SKIP"
            continue
        if rule[0] == ">=":
            grades[metric] = "PASS" if val >= rule[1] else "FAIL"
        elif rule[0] == "<=":
            grades[metric] = "PASS" if val <= rule[1] else "FAIL"
        elif rule[0] == "between":
            grades[metric] = "PASS" if rule[1] <= val <= rule[2] else "FAIL"

    grades["pass_count"] = sum(1 for v in grades.values() if v == "PASS")
    grades["total"] = sum(1 for v in grades.values() if v in ("PASS", "FAIL"))
    return grades


# ── Runner ────────────────────────────────────────────────────────────────────

def run_eval(version: str):
    """Run the eval dataset through the pipeline and score each output."""

    dataset_path = Path(__file__).parent / "eval_dataset.json"
    with open(dataset_path) as f:
        dataset = json.load(f)

    print(f"\n{'='*70}")
    print(f"  BLOG AGENT WRITING EVAL — Prompt Version: {version}")
    print(f"  Topics: {len(dataset)}  |  Metrics: 6 deterministic")
    print(f"{'='*70}\n")

    # Import pipeline
    from graph import run_blog_pipeline

    results = []

    for item in dataset:
        print(f"Running: [{item['id']}] {item['topic'][:50]}...")
        start = time.time()

        try:
            result = run_blog_pipeline(
                topic=item["topic"],
                audience=item["audience"],
                length=item["length"],
            )
            blog = result.get("final_blog", "")
            duration = round(time.time() - start, 1)

            scores = score_blog(blog, item["type"])
            grades = grade_scores(scores, item["length"])

            entry = {
                "id":       item["id"],
                "topic":    item["topic"],
                "type":     item["type"],
                "duration": duration,
                "scores":   scores,
                "grades":   grades,
                "blog_preview": blog[:200],
            }
            results.append(entry)

            # Print per-topic result
            print(f"  Done in {duration}s")
            print(f"  readability={scores['readability_score']}  "
                  f"avg_sent={scores['avg_sentence_length']}  "
                  f"cliches={scores['cliche_count']}  "
                  f"sections={scores['section_count']}  "
                  f"words={scores['word_count']}  "
                  f"double_tap={scores['double_tap_rate']}")
            print(f"  Pass: {grades['pass_count']}/{grades['total']}")
            print()

        except Exception as e:
            print(f"  FAILED: {e}\n")
            results.append({
                "id": item["id"],
                "topic": item["topic"],
                "type": item["type"],
                "error": str(e),
            })

    # ── Summary ───────────────────────────────────────────────────────────────
    successful = [r for r in results if "scores" in r]

    if successful:
        metrics = ["readability_score", "avg_sentence_length", "cliche_count",
                   "section_count", "word_count", "double_tap_rate"]

        print(f"\n{'='*70}")
        print(f"  SUMMARY — Version {version}")
        print(f"{'='*70}")
        print(f"  {'Metric':<25} {'Avg':>8}  {'Target':<20}  {'Pass Rate'}")
        print(f"  {'-'*25} {'-'*8}  {'-'*20}  {'-'*10}")

        targets_display = {
            "readability_score":    ">= 55",
            "avg_sentence_length":  "<= 20 words",
            "cliche_count":         "<= 3",
            "section_count":        "4-6 (short)",
            "word_count":           "600-800 (short)",
            "double_tap_rate":      "<= 0.10",
        }

        for metric in metrics:
            vals = [r["scores"][metric] for r in successful if metric in r.get("scores", {})]
            if not vals:
                continue
            avg = round(sum(vals) / len(vals), 2)
            passes = sum(1 for r in successful if r.get("grades", {}).get(metric) == "PASS")
            total = len(successful)
            print(f"  {metric:<25} {avg:>8}  {targets_display[metric]:<20}  {passes}/{total}")

        total_pass = sum(r.get("grades", {}).get("pass_count", 0) for r in successful)
        total_possible = sum(r.get("grades", {}).get("total", 0) for r in successful)
        overall_pct = round(total_pass / total_possible * 100, 1) if total_possible else 0

        print(f"\n  Overall Pass Rate : {total_pass}/{total_possible} = {overall_pct}%")
        print(f"  Prompt Version    : {version}")

    # Save results
    output_path = Path(__file__).parent / f"results_{version}.json"
    with open(output_path, "w") as f:
        json.dump({
            "version": version,
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
            "results": results,
        }, f, indent=2)

    print(f"\n  Results saved to: eval/results_{version}.json")
    print(f"{'='*70}\n")


def compare_versions(v1: str, v2: str):
    """Compare two eval result files side by side."""

    p1 = Path(__file__).parent / f"results_{v1}.json"
    p2 = Path(__file__).parent / f"results_{v2}.json"

    if not p1.exists():
        print(f"Results for {v1} not found. Run: python eval/eval_writer.py --version {v1}")
        return
    if not p2.exists():
        print(f"Results for {v2} not found. Run: python eval/eval_writer.py --version {v2}")
        return

    with open(p1) as f: data1 = json.load(f)
    with open(p2) as f: data2 = json.load(f)

    metrics = ["readability_score", "avg_sentence_length", "cliche_count",
               "section_count", "word_count", "double_tap_rate"]

    better_direction = {
        "readability_score":   "higher",
        "avg_sentence_length": "lower",
        "cliche_count":        "lower",
        "section_count":       "neutral",
        "word_count":          "neutral",
        "double_tap_rate":     "lower",
    }

    print(f"\n{'='*70}")
    print(f"  PROMPT COMPARISON: {v1} vs {v2}")
    print(f"{'='*70}")
    print(f"  {'Metric':<25} {v1:>8}  {v2:>8}  {'Better?':>10}")
    print(f"  {'-'*25} {'-'*8}  {'-'*8}  {'-'*10}")

    r1 = [r for r in data1["results"] if "scores" in r]
    r2 = [r for r in data2["results"] if "scores" in r]

    improvements = 0
    regressions = 0

    for metric in metrics:
        vals1 = [r["scores"][metric] for r in r1 if metric in r.get("scores", {})]
        vals2 = [r["scores"][metric] for r in r2 if metric in r.get("scores", {})]

        if not vals1 or not vals2:
            continue

        avg1 = round(sum(vals1) / len(vals1), 2)
        avg2 = round(sum(vals2) / len(vals2), 2)

        direction = better_direction[metric]
        if direction == "higher":
            better = "v2 ✅" if avg2 > avg1 else ("v1 ❌" if avg1 > avg2 else "tie")
            if avg2 > avg1: improvements += 1
            elif avg1 > avg2: regressions += 1
        elif direction == "lower":
            better = "v2 ✅" if avg2 < avg1 else ("v1 ❌" if avg1 < avg2 else "tie")
            if avg2 < avg1: improvements += 1
            elif avg1 < avg2: regressions += 1
        else:
            better = "—"

        print(f"  {metric:<25} {avg1:>8}  {avg2:>8}  {better:>10}")

    print(f"\n  Improvements : {improvements}/6 metrics")
    print(f"  Regressions  : {regressions}/6 metrics")

    if improvements > regressions:
        print(f"\n  VERDICT: {v2} is better. Ship it.")
    elif regressions > improvements:
        print(f"\n  VERDICT: {v1} is better. Revert {v2}.")
    else:
        print(f"\n  VERDICT: Mixed results. Review per-metric before deciding.")

    print(f"{'='*70}\n")


# ── Entry point ───────────────────────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Blog Agent writing eval")
    parser.add_argument("--version", type=str, help="Run eval for this prompt version (e.g. v1)")
    parser.add_argument("--compare", nargs=2, metavar=("V1", "V2"), help="Compare two versions")
    args = parser.parse_args()

    if args.compare:
        compare_versions(args.compare[0], args.compare[1])
    elif args.version:
        run_eval(args.version)
    else:
        print("Usage:")
        print("  python eval/eval_writer.py --version v1")
        print("  python eval/eval_writer.py --version v2")
        print("  python eval/eval_writer.py --compare v1 v2")
