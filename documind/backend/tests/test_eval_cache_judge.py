"""Cache correctness and the judge-validation tooling."""
import csv
import json
import math
import random

import pytest

from app.eval import cache, judge_check, stats


# ---------- cache ----------
def test_embedder_only_pays_for_misses_and_never_mixes_models(tmp_path):
    kv = cache.KV(tmp_path / "c.sqlite")
    calls = []

    def fake_embed(texts):
        calls.append(list(texts))
        return [[float(len(t))] for t in texts]

    embed = cache.cached_embedder(fake_embed, "voyage:512", kv)
    assert embed(["aa", "b"]) == [[2.0], [1.0]]
    assert embed(["aa", "b", "ccc"]) == [[2.0], [1.0], [3.0]]
    assert calls == [["aa", "b"], ["ccc"]]  # second call only embedded the new text

    other_model = cache.cached_embedder(fake_embed, "openai:512", kv)
    other_model(["aa"])
    assert calls[-1] == ["aa"]  # a different model identity must not reuse cached vectors


def test_embedder_without_cache_passes_through():
    assert cache.cached_embedder(lambda t: [[1.0] for _ in t], "x", None)(["a"]) == [[1.0]]


def test_cached_llm_and_rerank(tmp_path):
    kv = cache.KV(tmp_path / "c.sqlite")
    seen = []

    class LLM:
        def invoke(self, messages):
            seen.append(messages)

            class R:
                content = "reply"

            return R()

    llm = cache.CachedLLM(LLM(), "m", kv)
    msgs = [{"role": "user", "content": "hi"}]
    assert llm.invoke(msgs).content == llm.invoke(msgs).content == "reply" and len(seen) == 1
    llm.invoke([{"role": "user", "content": "different"}])
    assert len(seen) == 2

    n = []
    rr = cache.cached_rerank(lambda q, d, k: n.append(1) or [(1, 0.9), (0, 0.1)], kv)
    assert rr("q", ["a", "b"], 2) == [(1, 0.9), (0, 0.1)]
    assert rr("q", ["a", "b"], 2) == [(1, 0.9), (0, 0.1)] and len(n) == 1
    assert rr("q", ["a", "b"], 1) is not None and len(n) == 2  # top_n is part of the key


# ---------- judge validation ----------
def scored_rows(n=60, seed=1, biased=False):
    rng = random.Random(seed)
    rows = []
    for i in range(n):
        faithful = rng.random() < 0.6
        answer = "word " * (5 + (i if biased else rng.randrange(40)))
        score = (0.8 if faithful else 0.2) + rng.uniform(-0.15, 0.15) + (0.004 * len(answer) if biased else 0)
        rows.append({"id": f"q{i}", "question": f"q{i}?", "reference": "r", "answer": answer, "contexts": ["c1", "c2"],
                     "_faithful": faithful,
                     "metrics": {"ragas_faithfulness": min(1.0, max(0.0, score)), "ragas_answer_relevancy": 0.7}})
    return rows


def test_export_is_blind_and_spread_across_the_score_range(tmp_path):
    rows = scored_rows()
    scored = tmp_path / "scored.json"
    scored.write_text(json.dumps({"rows": rows}))
    sheet, key = tmp_path / "labels.csv", tmp_path / "key.json"
    judge_check.export(str(scored), 20, str(sheet), str(key), seed=0)

    text = sheet.read_text(encoding="utf-8")
    assert "ragas" not in text and "judge" not in text.lower()  # the labeller must not see the judge's verdict
    ids = [r["id"] for r in csv.DictReader(open(sheet, encoding="utf-8"))]
    k = json.loads(key.read_text())
    assert len(ids) == 20 and set(ids) == set(k)
    scores = sorted(v["ragas_faithfulness"] for v in k.values())
    assert scores[0] < 0.4 and scores[-1] > 0.7  # sampled both low and high judge scores


def test_agreement_for_a_good_judge_and_a_random_one():
    human = {f"q{i}": int(i % 2 == 0) for i in range(40)}
    good = {k: (0.9 if v else 0.1) for k, v in human.items()}
    r = judge_check.agreement(good, human, 0.5)
    assert r["accuracy"] == 1.0 and r["kappa"] == 1.0 and r["false_accept_rate"] == 0.0
    rng = random.Random(0)
    noisy = {k: rng.random() for k in human}
    r2 = judge_check.agreement(noisy, human, 0.5)
    assert abs(r2["kappa"]) < 0.45 and r2["accuracy_ci"][0] < 0.5 < r2["accuracy_ci"][1] + 0.3
    assert "poor" in judge_check.interpret_kappa(0.1) and "substantial" in judge_check.interpret_kappa(0.7)


def test_agreement_reports_the_dangerous_error_separately():
    human = {f"q{i}": 0 for i in range(20)} | {f"q{i}": 1 for i in range(20, 40)}
    always_yes = {k: 0.9 for k in human}  # a lenient judge that accepts everything
    r = judge_check.agreement(always_yes, human, 0.5)
    assert r["false_accept_rate"] == 1.0 and r["accuracy"] == 0.5
    assert "error" in judge_check.agreement({"a": 1.0}, {"a": 1}, 0.5)  # too few labels


def test_length_bias_detector():
    biased = judge_check.length_bias(scored_rows(60, biased=True), "ragas_faithfulness")
    clean = judge_check.length_bias(scored_rows(60, biased=False), "ragas_faithfulness")
    assert biased["spearman"] > 0.5
    assert abs(clean["spearman"]) < 0.35


def test_full_agree_flow_from_files(tmp_path):
    rows = scored_rows(60)
    scored = tmp_path / "scored.json"
    scored.write_text(json.dumps({"rows": rows}))
    sheet, key = tmp_path / "labels.csv", tmp_path / "key.json"
    judge_check.export(str(scored), 30, str(sheet), str(key))
    truth = {r["id"]: r["_faithful"] for r in rows}
    out = tmp_path / "filled.csv"
    with open(sheet, encoding="utf-8") as f, open(out, "w", newline="", encoding="utf-8") as g:
        reader = csv.DictReader(f)
        w = csv.DictWriter(g, fieldnames=reader.fieldnames)
        w.writeheader()
        for r in reader:
            r["human_faithful"] = "1" if truth[r["id"]] else "0"
            r["human_relevant"] = "1"
            w.writerow(r)
    report = judge_check.agree(str(out), str(key), str(scored), 0.5)
    assert report["faithfulness"]["accuracy"] > 0.9 and "kappa_reading" in report["faithfulness"]
    assert "length_bias" in report["faithfulness"]
