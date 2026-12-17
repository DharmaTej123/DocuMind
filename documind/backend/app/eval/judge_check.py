"""
Validate the LLM judge against human labels. Standard library only (no `app` imports).

An LLM-as-judge number means nothing until you know how often it agrees with a person.
This tool closes that loop in two steps:

  1. export  Samples scored answers (spread across the judge's score range, so you see its
             mistakes at both ends) and writes a BLIND labelling sheet: the judge's scores are
             withheld so they can't anchor you. A separate key file holds them.
  2. agree   After you fill in the human columns, reports judge-vs-human agreement:
             accuracy with a Wilson interval, Cohen's kappa, a confusion matrix, the
             false-accept rate (judge says faithful, human says not: the dangerous error), and
             a length-bias check (does the judge score longer answers higher?).

How to label (one row each, answer 1 or 0 in the human_* columns):
  human_faithful  1 if EVERY claim in the answer is supported by the contexts shown, else 0
  human_relevant  1 if the answer actually addresses the question, else 0

Usage:
    python judge_check.py export --scored eval_runs/generation_scored.json --n 40 --sheet labels.csv --key labels_key.json
    python judge_check.py agree  --sheet labels_filled.csv --key labels_key.json --scored eval_runs/generation_scored.json
"""
import argparse
import csv
import json
import os
import random
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from stats import cohen_kappa, mean, spearman, wilson  # noqa: E402

PAIRS = (
    ("faithfulness", "human_faithful", "ragas_faithfulness"),
    ("answer_relevancy", "human_relevant", "ragas_answer_relevancy"),
)


def spread_sample(rows: list[dict], key: str, n: int, seed: int) -> list[dict]:
    """n rows spread evenly across the judge's score range (lowest to highest), so errors at both ends get labelled."""
    scored = sorted((r for r in rows if key in r["metrics"]), key=lambda r: r["metrics"][key])
    if len(scored) <= n:
        return scored
    rng = random.Random(seed)
    step = len(scored) / n
    return [scored[min(len(scored) - 1, int(i * step + rng.random() * step))] for i in range(n)]


def export(scored_path: str, n: int, sheet: str, key_path: str, seed: int = 0) -> None:
    with open(scored_path, encoding="utf-8") as f:
        payload = json.load(f)
    rows = [r for r in payload["rows"] if "ragas_faithfulness" in r["metrics"]]
    if not rows:
        raise SystemExit("no RAGAS-scored rows in that file; run score.py first")
    picked = spread_sample(rows, "ragas_faithfulness", n, seed)
    random.Random(seed + 1).shuffle(picked)  # labeller must not see rows in score order

    with open(sheet, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["id", "question", "reference_answer", "model_answer", "contexts_shown_to_model", "human_faithful", "human_relevant", "notes"])
        for r in picked:
            w.writerow([r["id"], r["question"], r["reference"], r["answer"], "\n---\n".join(r["contexts"]), "", "", ""])
    with open(key_path, "w", encoding="utf-8") as f:
        json.dump({r["id"]: {k: r["metrics"].get(k) for k in ("ragas_faithfulness", "ragas_answer_relevancy")} for r in picked}, f, indent=2)
    print(f"{len(picked)} rows -> {sheet} (judge scores withheld in {key_path}). Fill human_faithful / human_relevant with 1 or 0.")


def _read_labels(sheet: str, column: str) -> dict[str, int]:
    out = {}
    with open(sheet, newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            v = (r.get(column) or "").strip()
            if v in ("0", "1"):
                out[r["id"]] = int(v)
    return out


def agreement(judge_scores: dict[str, float], human: dict[str, int], threshold: float) -> dict:
    ids = sorted(set(judge_scores) & set(human))
    if len(ids) < 10:
        return {"n": len(ids), "error": "need at least 10 labelled rows for a meaningful agreement estimate"}
    j = [1 if judge_scores[i] >= threshold else 0 for i in ids]
    h = [human[i] for i in ids]
    tp = sum(1 for a, b in zip(j, h) if a == 1 and b == 1)
    tn = sum(1 for a, b in zip(j, h) if a == 0 and b == 0)
    fp = sum(1 for a, b in zip(j, h) if a == 1 and b == 0)  # judge accepts, human rejects
    fn = sum(1 for a, b in zip(j, h) if a == 0 and b == 1)
    acc_lo, acc_hi = wilson(tp + tn, len(ids))
    kappa = cohen_kappa(j, h) if len(set(j)) > 1 or len(set(h)) > 1 else float("nan")
    return {
        "n": len(ids), "threshold": threshold,
        "accuracy": (tp + tn) / len(ids), "accuracy_ci": [acc_lo, acc_hi],
        "kappa": kappa,
        "confusion": {"judge_yes_human_yes": tp, "judge_no_human_no": tn, "judge_yes_human_no": fp, "judge_no_human_yes": fn},
        "false_accept_rate": fp / (fp + tn) if (fp + tn) else float("nan"),
        "human_rate": sum(h) / len(h),
        "rank_corr_with_human": spearman([judge_scores[i] for i in ids], [float(human[i]) for i in ids]),
    }


def interpret_kappa(k: float) -> str:
    if k != k:
        return "undefined (one label never varied)"
    if k >= 0.8:
        return "almost perfect"
    if k >= 0.6:
        return "substantial: usable for tracking trends"
    if k >= 0.4:
        return "moderate: use with caution, never as the only gate"
    return "poor: do not make decisions on this judge"


def length_bias(rows: list[dict], key: str) -> dict:
    """Spearman correlation between answer length and judge score. Near 0 is good; clearly positive suggests verbosity bias."""
    pairs = [(len(r["answer"]), r["metrics"][key]) for r in rows if key in r["metrics"]]
    if len(pairs) < 10:
        return {"n": len(pairs), "error": "too few rows"}
    return {"n": len(pairs), "spearman": spearman([p[0] for p in pairs], [p[1] for p in pairs])}


def agree(sheet: str, key_path: str, scored_path: str, threshold: float) -> dict:
    with open(key_path, encoding="utf-8") as f:
        key = json.load(f)
    with open(scored_path, encoding="utf-8") as f:
        rows = json.load(f)["rows"]
    report: dict = {}
    for name, human_col, judge_key in PAIRS:
        human = _read_labels(sheet, human_col)
        judge = {i: v[judge_key] for i, v in key.items() if v.get(judge_key) is not None}
        res = agreement(judge, human, threshold)
        res["length_bias"] = length_bias(rows, judge_key)
        if "kappa" in res:
            res["kappa_reading"] = interpret_kappa(res["kappa"])
        report[name] = res
    return report


def main() -> None:
    ap = argparse.ArgumentParser(description="Validate the RAGAS judge against human labels.")
    sub = ap.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser("export")
    e.add_argument("--scored", required=True)
    e.add_argument("--n", type=int, default=40)
    e.add_argument("--sheet", default="judge_labels.csv")
    e.add_argument("--key", default="judge_labels_key.json")
    e.add_argument("--seed", type=int, default=0)
    a = sub.add_parser("agree")
    a.add_argument("--sheet", required=True)
    a.add_argument("--key", default="judge_labels_key.json")
    a.add_argument("--scored", required=True)
    a.add_argument("--threshold", type=float, default=0.5)
    args = ap.parse_args()

    if args.cmd == "export":
        export(args.scored, args.n, args.sheet, args.key, args.seed)
        return
    report = agree(args.sheet, args.key, args.scored, args.threshold)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
