"""The golden set must stay valid against the real corpus, and the validator must actually catch defects."""
import copy

import pytest

from app.eval import golden

DOCS = golden.corpus_docs(golden.DEFAULT_CORPUS)
pytestmark = pytest.mark.skipif(not DOCS, reason="sample corpus not found (data/sample_docs/fastapi)")


def test_shipped_golden_set_is_valid():
    items = golden.load()
    errors, _ = golden.validate(items, DOCS)
    assert errors == [], "\n".join(errors)


def test_set_composition_is_reported_honestly():
    items = golden.load()
    assert len(items) >= 40
    assert any(not i["answerable"] for i in items), "needs unanswerable questions to test refusal"
    assert {"followup", "cross_doc", "paraphrase", "exact_token"} <= {i["category"] for i in items}
    assert "descriptive only" in golden.describe(items)


def test_split_is_deterministic_and_leaves_a_held_out_test_set():
    items = golden.load()
    assert [golden.split_of(i["id"]) for i in items] == [golden.split_of(i["id"]) for i in items]
    test = golden.select(items, "test")
    dev = golden.select(items, "dev")
    assert test and dev and len(test) + len(dev) == len(items)
    assert not {i["id"] for i in test} & {i["id"] for i in dev}


def _errors_after(mutate):
    items = copy.deepcopy(golden.load())
    mutate({i["id"]: i for i in items})
    return golden.validate(items, DOCS)[0]


@pytest.mark.parametrize(
    "label, mutate, expected",
    [
        ("snippet absent", lambda d: d["g001"]["evidence"][0].update(snippet="this sentence is nowhere in the document"), "not found in"),
        ("wrong doc", lambda d: d["g001"]["evidence"][0].update(doc="tutorial_cors.md"), "not found in"),
        ("missing doc", lambda d: d["g001"]["evidence"][0].update(doc="nope.md"), "not in the corpus"),
        ("straddles chunks", lambda d: d["g023"]["evidence"][0].update(doc="tutorial_cors.md", snippet='they use different protocols or ports, so, they are different "origins". ## Steps'), "split across chunks"),
        ("answerable topic marked absent", lambda d: d["g042"].update(absent_terms=["CORSMiddleware"]), "may be answerable"),
        ("duplicate id", lambda d: d["g002"].update(id="g001"), "duplicate id"),
        ("duplicate question", lambda d: d["g002"].update(question=d["g001"]["question"]), "duplicate question"),
        ("unknown category", lambda d: d["g001"].update(category="vibes"), "unknown category"),
        ("no reference", lambda d: d["g001"].pop("reference"), "needs a reference"),
        ("no evidence", lambda d: d["g001"].update(evidence=[]), "needs evidence"),
        ("followup without history", lambda d: d["g039"].update(history=[]), "needs history"),
        ("cross_doc from one doc", lambda d: d["g034"]["evidence"][1].update(doc="tutorial_cookie-params.md", snippet=d["g034"]["evidence"][0]["snippet"]), "2+ different docs"),
        ("multi_evidence with one item", lambda d: d["g007"].update(evidence=d["g007"]["evidence"][:1]), "needs 2+ evidence"),
        ("snippet too short", lambda d: d["g001"]["evidence"][0].update(snippet="the"), "too short"),
        ("unanswerable with evidence", lambda d: d["g042"].update(evidence=[{"doc": "tutorial_cors.md", "snippet": "x" * 30}]), "must not list evidence"),
    ],
)
def test_validator_catches_defect(label, mutate, expected):
    errors = _errors_after(mutate)
    assert any(expected in e for e in errors), f"{label}: expected '{expected}' in {errors}"


def test_lexical_overlap_flags_questions_that_copy_the_answer():
    assert golden.lexical_overlap("What is the default max_age?", "Sets a maximum time. Defaults to 600") < 0.8
    assert golden.lexical_overlap("response model priority", "the response model will take priority") == 1.0
