"""The regression gate: what fails the build, what only warns, and what it refuses to compare."""
import random

import pytest

from app.eval import ablate, compare, harness


def result(name, values, golden="g1", corpus="c1", embedding="anthropic:voyage:512"):
    rows = [
        {"id": f"q{i:03d}", "category": "lookup", "metrics": {"ctx_recall@3": v, "ctx_mrr": v, "ctx_hit@3": v, "ctx_ndcg@3": v, "cand_recall@8": v}}
        for i, v in enumerate(values)
    ]
    return {
        "meta": {"config": {"name": name}, "golden_fingerprint": golden, "corpus_fingerprint": corpus,
                 "embedding": embedding, "n_questions": len(rows), "git_sha": "abc", },
        "rows": rows,
        "aggregate": {"overall": {m: {"n": len(rows), "mean": sum(values) / len(values), "ci_low": 0, "ci_high": 1}
                                  for m in ("ctx_recall@3", "ctx_mrr", "cand_recall@8")}},
    }


BASE_VALUES = [1.0] * 30 + [0.0] * 10  # 0.75
RULES = {"ctx_recall@3": {"floor": 0.6, "max_drop": 0.05}}


def test_identical_runs_pass():
    ok, report = compare.gate(result("b", BASE_VALUES), result("c", BASE_VALUES), RULES)
    assert ok and report[0].startswith("ok")


def test_material_and_significant_drop_fails():
    worse = [1.0] * 20 + [0.0] * 20  # 0.50 on the same questions, lost 10 that used to pass
    ok, report = compare.gate(result("b", BASE_VALUES), result("c", worse), RULES)
    assert not ok and report[0].startswith("FAIL")


def test_drop_inside_the_noise_only_warns():
    base = [1.0] * 6 + [0.0] * 4
    worse = [1.0] * 5 + [0.0] * 5  # one question flipped out of ten
    ok, report = compare.gate(result("b", base), result("c", worse), {"ctx_recall@3": {"floor": 0.0, "max_drop": 0.05}})
    assert ok and report[0].startswith("WARN") and "within noise" in report[0]


def test_floor_breach_fails_even_with_no_change_from_baseline():
    low = [1.0] * 10 + [0.0] * 30
    ok, report = compare.gate(result("b", low), result("c", low), RULES)
    assert not ok and "below floor" in report[0]


def test_improvement_passes():
    better = [1.0] * 38 + [0.0] * 2
    ok, report = compare.gate(result("b", BASE_VALUES), result("c", better), RULES)
    assert ok


@pytest.mark.parametrize("field, value", [("golden", "g2"), ("corpus", "c2"), ("embedding", "openai:x:512")])
def test_refuses_to_compare_runs_on_different_inputs(field, value):
    ok, report = compare.gate(result("b", BASE_VALUES), result("c", BASE_VALUES, **{field: value}), RULES)
    assert not ok and report[0].startswith("CANNOT COMPARE")


def test_report_says_how_small_a_regression_the_set_can_see():
    _, report = compare.gate(result("b", BASE_VALUES), result("c", BASE_VALUES), RULES)
    assert "smallest detectable drop" in report[0]


def test_paired_comparison_beats_unpaired_noise():
    rng = random.Random(0)
    a = [rng.random() for _ in range(40)]
    b = [min(1.0, x + 0.1) for x in a]  # same questions, every one a bit better
    p = compare.paired(result("a", a), result("b", b), "ctx_recall@3")
    assert p["ci_low"] > 0 and compare.verdict(p) == "better"


def test_ablation_report_renders_with_cis_and_a_power_note():
    steps = [result(f"s{i}", v) for i, v in enumerate([[0.4] * 40, [0.6] * 20 + [0.2] * 20, [0.8] * 30 + [0.4] * 10])]
    for r in steps:
        r["aggregate"]["overall"].setdefault("ctx_mrr", {"n": 40, "mean": 0.5, "ci_low": 0.4, "ci_high": 0.6})
    text = ablate.markdown_report(steps)
    assert "paired, vs the previous step" in text and "How much to trust this" in text and "smallest single-step" in text
    assert [c.name for c in ablate.LADDER][0] == "1_naive" and len(ablate.LADDER) == 6
    assert harness.Config().prefix == "full"
