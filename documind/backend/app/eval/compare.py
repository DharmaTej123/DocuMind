"""
Compare two evaluation result files, and gate CI on regressions.

Comparisons are PAIRED: the same questions under both configurations, bootstrapped over the
per-question differences. A change is only called an improvement or a regression when the
95% interval of the difference excludes zero; everything else is "no detectable change",
which is a different statement from "no change".

The gate (`--gate`) fails the build when a metric is both materially AND significantly
worse than the committed baseline, or falls below an absolute floor. It also prints the
smallest regression this question set could even detect, so a green gate is not mistaken for
proof of no regression.

Usage:
    python -m app.eval.compare base.json new.json
    python -m app.eval.compare --gate --baseline app/eval/baselines/retrieval.json --candidate eval_runs/new.json
"""
import argparse
import json
import math
import sys
from pathlib import Path
from typing import Optional

from app.eval import stats

DEFAULT_METRICS = ("ctx_recall@3", "ctx_hit@3", "ctx_mrr", "ctx_ndcg@3", "cand_recall@8")

# Defaults for the CI gate. floor: absolute minimum for the mean. max_drop: how much worse than
# the baseline counts as material. Tune from real runs; these are starting points, not facts.
DEFAULT_GATE = {
    "ctx_recall@3": {"floor": 0.60, "max_drop": 0.05},
    "ctx_mrr": {"floor": 0.45, "max_drop": 0.05},
}


def load(path) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _by_id(result: dict, metric: str) -> dict[str, float]:
    return {r["id"]: r["metrics"][metric] for r in result["rows"] if metric in r["metrics"]}


def paired(a: dict, b: dict, metric: str, seed: int = 0) -> dict:
    """Paired bootstrap of (b - a) for one metric over the questions both runs scored."""
    av, bv = _by_id(a, metric), _by_id(b, metric)
    ids = sorted(set(av) & set(bv))
    if not ids:
        return {"n": 0, "diff": float("nan"), "ci_low": float("nan"), "ci_high": float("nan"), "p": float("nan"), "sd": float("nan")}
    xs, ys = [av[i] for i in ids], [bv[i] for i in ids]
    res = stats.paired_bootstrap(xs, ys, seed=seed)
    diffs = [y - x for x, y in zip(xs, ys) if not (math.isnan(x) or math.isnan(y))]
    mu = stats.mean(diffs) if diffs else float("nan")
    res["sd"] = math.sqrt(sum((d - mu) ** 2 for d in diffs) / max(1, len(diffs) - 1)) if len(diffs) > 1 else float("nan")
    return res


def verdict(p: dict) -> str:
    if p["n"] == 0 or math.isnan(p["diff"]):
        return "no data"
    if p["ci_low"] > 0:
        return "better"
    if p["ci_high"] < 0:
        return "WORSE"
    return "no detectable change"


def _comparable(a: dict, b: dict) -> list[str]:
    """Reasons the two runs should not be compared, empty if fine."""
    problems = []
    ma, mb = a["meta"], b["meta"]
    if ma.get("golden_fingerprint") != mb.get("golden_fingerprint"):
        problems.append("different golden sets (question set changed since the baseline)")
    if ma.get("corpus_fingerprint") != mb.get("corpus_fingerprint"):
        problems.append("different corpora")
    if ma.get("embedding") != mb.get("embedding"):
        problems.append(f"different embedding models ({ma.get('embedding')} vs {mb.get('embedding')})")
    return problems


def render(a: dict, b: dict, metrics=DEFAULT_METRICS) -> str:
    lines = [f"{a['meta']['config']['name']}  ->  {b['meta']['config']['name']}   (paired, same questions)"]
    lines.append(f"{'metric':15s} {'A':>7s} {'B':>7s} {'B-A':>8s} {'95% CI of B-A':>20s}  verdict")
    for m in metrics:
        p = paired(a, b, m)
        mean_a = stats.mean(list(_by_id(a, m).values()))
        mean_b = stats.mean(list(_by_id(b, m).values()))
        lines.append(
            f"{m:15s} {mean_a:7.3f} {mean_b:7.3f} {p['diff']:+8.3f} [{p['ci_low']:+.3f}, {p['ci_high']:+.3f}]  {verdict(p)}  (n={p['n']})"
        )
    return "\n".join(lines)


def gate(baseline: dict, candidate: dict, rules: Optional[dict] = None) -> tuple[bool, list[str]]:
    """Returns (passed, report lines). Fails on a significant, material drop or an absolute-floor breach."""
    rules = rules or DEFAULT_GATE
    report: list[str] = []
    failed = False

    problems = _comparable(baseline, candidate)
    if problems:
        return False, ["CANNOT COMPARE: " + "; ".join(problems) + ". Regenerate the baseline (--write-baseline) on the new inputs."]

    for metric, rule in rules.items():
        p = paired(baseline, candidate, metric)
        cand_mean = stats.mean(list(_by_id(candidate, metric).values()))
        status = "ok"
        notes = []
        if cand_mean < rule["floor"]:
            status, failed = "FAIL", True
            notes.append(f"mean {cand_mean:.3f} below floor {rule['floor']}")
        significant_drop = p["n"] > 0 and p["ci_high"] < 0
        material_drop = p["n"] > 0 and p["diff"] <= -rule["max_drop"]
        if significant_drop and material_drop:
            status, failed = "FAIL", True
            notes.append(f"dropped {p['diff']:+.3f} (CI [{p['ci_low']:+.3f}, {p['ci_high']:+.3f}] excludes 0)")
        elif material_drop:
            status = status if status == "FAIL" else "WARN"
            notes.append(f"dropped {p['diff']:+.3f} but within noise (CI [{p['ci_low']:+.3f}, {p['ci_high']:+.3f}])")
        elif significant_drop:
            status = status if status == "FAIL" else "WARN"
            notes.append(f"small but significant drop {p['diff']:+.3f}")
        mdd = stats.min_detectable_diff(p["n"], p["sd"]) if p["n"] and not math.isnan(p["sd"]) else float("nan")
        report.append(
            f"{status:4s} {metric:14s} {cand_mean:.3f} (baseline {stats.mean(list(_by_id(baseline, metric).values())):.3f}); "
            + ("; ".join(notes) or "no meaningful change")
            + f"  [n={p['n']}, smallest detectable drop ~{mdd:.2f}]"
        )
    return (not failed), report


def main() -> None:
    ap = argparse.ArgumentParser(description="Compare evaluation results or gate a candidate on a baseline.")
    ap.add_argument("files", nargs="*", help="A.json B.json for a comparison")
    ap.add_argument("--gate", action="store_true")
    ap.add_argument("--baseline")
    ap.add_argument("--candidate")
    ap.add_argument("--rules", help="JSON file overriding the gate rules")
    ap.add_argument("--write-baseline", help="copy --candidate to this path as the new baseline")
    ap.add_argument("--metrics", nargs="*", default=list(DEFAULT_METRICS))
    args = ap.parse_args()

    if args.write_baseline:
        Path(args.write_baseline).parent.mkdir(parents=True, exist_ok=True)
        Path(args.write_baseline).write_text(Path(args.candidate).read_text(encoding="utf-8"), encoding="utf-8")
        print(f"baseline written: {args.write_baseline}")
        return
    if args.gate:
        if not (args.baseline and args.candidate):
            ap.error("--gate needs --baseline and --candidate")
        if not Path(args.baseline).exists():
            print(f"no baseline at {args.baseline}: nothing to compare against. Create one with --write-baseline after a reviewed run.")
            sys.exit(2)
        rules = json.loads(Path(args.rules).read_text()) if args.rules else None
        passed, report = gate(load(args.baseline), load(args.candidate), rules)
        print("\n".join(report))
        print("GATE:", "PASS" if passed else "FAIL")
        sys.exit(0 if passed else 1)
    if len(args.files) != 2:
        ap.error("give two result files to compare")
    a, b = load(args.files[0]), load(args.files[1])
    for problem in _comparable(a, b):
        print("WARNING:", problem)
    print(render(a, b, args.metrics))


if __name__ == "__main__":
    main()
