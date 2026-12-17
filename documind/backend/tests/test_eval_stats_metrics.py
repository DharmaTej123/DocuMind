"""Unit tests for eval/stats.py and eval/metrics.py. Standard library only, no API keys."""
import math

import pytest

from app.eval import metrics, stats


# ---------- stats ----------
def test_wilson_matches_hand_calculation_for_a_perfect_small_sample():
    # The four-question set the project started with: 4/4 "correct" says very little.
    lo, hi = stats.wilson(4, 4)
    assert lo == pytest.approx(0.510, abs=0.005)
    assert hi == pytest.approx(1.0, abs=1e-9)


def test_wilson_is_wider_for_small_n():
    narrow = stats.wilson(80, 100)
    wide = stats.wilson(8, 10)
    assert (wide[1] - wide[0]) > (narrow[1] - narrow[0])
    assert stats.wilson(0, 10)[0] == pytest.approx(0.0, abs=1e-12)
    assert stats.wilson(10, 10)[1] == pytest.approx(1.0, abs=1e-12)


def test_bootstrap_ci_brackets_the_mean_and_is_deterministic():
    values = [0, 1, 1, 1, 0, 1, 1, 0, 1, 1]
    lo, hi = stats.bootstrap_ci(values, seed=3)
    assert lo <= stats.mean(values) <= hi
    assert stats.bootstrap_ci(values, seed=3) == (lo, hi)
    assert stats.bootstrap_ci([0.5]) == (0.5, 0.5)
    assert all(math.isnan(x) for x in stats.bootstrap_ci([]))


def test_paired_bootstrap_detects_a_real_shift_and_not_noise():
    a = [0.0, 1.0] * 20
    shifted = [min(1.0, x + 0.3) for x in a]
    real = stats.paired_bootstrap(a, shifted)
    assert real["diff"] > 0 and real["ci_low"] > 0 and real["p"] < 0.05
    noise = stats.paired_bootstrap(a, a)
    assert noise["diff"] == 0 and noise["ci_low"] <= 0 <= noise["ci_high"]
    with pytest.raises(ValueError):
        stats.paired_bootstrap([1], [1, 2])


def test_paired_bootstrap_skips_missing_pairs():
    r = stats.paired_bootstrap([1.0, None, 0.0], [1.0, 1.0, float("nan")])
    assert r["n"] == 1


def test_power_helpers_are_consistent():
    delta = stats.min_detectable_diff(n=50, sd_of_diffs=0.4)
    assert stats.required_n(delta, 0.4) <= 51  # round trip
    assert stats.min_detectable_diff(200, 0.4) < stats.min_detectable_diff(50, 0.4)


def test_kappa_and_spearman():
    assert stats.cohen_kappa([1, 1, 0, 0], [1, 1, 0, 0]) == 1.0
    assert stats.cohen_kappa([1, 1, 0, 0], [1, 0, 1, 0]) == pytest.approx(0.0)
    assert stats.cohen_kappa([1, 1, 1, 1], [1, 1, 1, 1]) == 1.0
    assert stats.spearman([1, 2, 3, 4], [10, 20, 30, 40]) == pytest.approx(1.0)
    assert stats.spearman([1, 2, 3, 4], [4, 3, 2, 1]) == pytest.approx(-1.0)
    assert stats.spearman([1, 1, 1, 1], [1, 2, 3, 4]) != stats.spearman([1, 1, 1, 1], [1, 2, 3, 4])  # NaN: no variance


# ---------- metrics ----------
def chunk(text, doc="a.md"):
    return {"doc": doc, "content": text}


EV1 = {"doc": "a.md", "snippet": "the answer lives here"}
EV2 = {"doc": "a.md", "snippet": "a second required fact"}


def test_normalisation_ignores_markdown_emphasis_and_whitespace():
    assert metrics.norm("**Bold**  `code`\n text") == "bold code text"
    assert metrics.chunk_matches(chunk("The   *answer*\nlives `here`."), EV1)
    assert not metrics.chunk_matches(chunk("the answer lives here", doc="b.md"), EV1)  # wrong document


def test_perfect_ranking():
    m = metrics.retrieval_metrics([chunk("the answer lives here"), chunk("x"), chunk("y")], [EV1], ks=(1, 3))
    assert m["hit@1"] == 1 and m["recall@1"] == 1 and m["mrr"] == 1.0 and m["ndcg@3"] == pytest.approx(1.0)


def test_relevant_chunk_at_rank_three():
    m = metrics.retrieval_metrics([chunk("x"), chunk("y"), chunk("the answer lives here")], [EV1], ks=(1, 2, 3))
    assert m["hit@2"] == 0 and m["hit@3"] == 1
    assert m["mrr"] == pytest.approx(1 / 3)
    assert m["ndcg@3"] == pytest.approx(1 / math.log2(4))  # one relevant item at rank 3, ideal is rank 1


def test_miss_scores_zero_everywhere():
    m = metrics.retrieval_metrics([chunk("x"), chunk("y")], [EV1], ks=(3,))
    assert m["hit@3"] == m["recall@3"] == m["mrr"] == m["ndcg@3"] == 0


def test_recall_counts_evidence_items_not_chunks():
    both_in_one = chunk("the answer lives here and a second required fact")
    assert metrics.retrieval_metrics([both_in_one], [EV1, EV2], ks=(3,))["recall@3"] == 1.0
    only_one = metrics.retrieval_metrics([chunk("the answer lives here")], [EV1, EV2], ks=(3,))
    assert only_one["recall@3"] == 0.5


def test_ndcg_never_exceeds_one_when_snippet_repeats_in_overlapping_chunks():
    dupes = [chunk("the answer lives here"), chunk("the answer lives here too")]
    assert metrics.retrieval_metrics(dupes, [EV1], ks=(3,))["ndcg@3"] <= 1.0
    # with the true count of relevant chunks in the index, duplicates rank ideally
    assert metrics.retrieval_metrics(dupes, [EV1], ks=(3,), n_relevant_total=2)["ndcg@3"] == pytest.approx(1.0)


def test_generation_checks():
    assert metrics.key_fact_coverage("Use **StaticFiles** and mount it", ["staticfiles", "mount", "nope"]) == pytest.approx(2 / 3)
    assert math.isnan(metrics.key_fact_coverage("anything", []))
    refusal = "I couldn't find the answer to that in your uploaded documents. Try rephrasing."
    assert metrics.is_refusal(refusal) and not metrics.is_refusal("It defaults to GET [1].")
    assert metrics.citation_valid("It is 600 [1][2].", 3) == 1.0
    assert metrics.citation_valid("It is 600 [4].", 3) == 0.0  # points at a chunk that wasn't provided
    assert metrics.citation_valid("It is 600.", 3) == 0.0       # no citation at all
    assert math.isnan(metrics.citation_valid(refusal, 3))


def test_generation_metrics_by_question_type():
    answerable = {"answerable": True, "key_facts": ["600"]}
    unanswerable = {"answerable": False}
    refusal = "I couldn't find the answer to that in your uploaded documents."
    assert metrics.generation_metrics(unanswerable, refusal, 3) == {"correct_refusal": 1.0}
    assert metrics.generation_metrics(unanswerable, "It costs $5 [1].", 3) == {"correct_refusal": 0.0}
    good = metrics.generation_metrics(answerable, "600 seconds [1]", 3)
    assert good == {"false_refusal": 0.0, "key_fact_coverage": 1.0, "citation_valid": 1.0}
    assert metrics.generation_metrics(answerable, refusal, 3) == {"false_refusal": 1.0, "key_fact_coverage": 0.0}
