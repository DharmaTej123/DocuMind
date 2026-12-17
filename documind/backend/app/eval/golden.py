"""
Golden question set: loading, validation, splits.

File format: JSON Lines, one question per line (golden_set.jsonl):
  id            unique, stable ("g001"); never reuse an id
  question      what the user types
  category      lookup | paraphrase | exact_token | multi_evidence | cross_doc | followup | unanswerable
  answerable    false = the corpus does not contain the answer; the system must decline
  reference     human-written ground-truth answer (answerable only)
  evidence      [{"doc": "tutorial_cors.md", "snippet": "verbatim text from that doc"}]
                the gold passages. Short (a sentence), copied exactly, inside one chunk.
  key_facts     substrings a correct answer must contain (lexical check; optional)
  history       earlier turns [{"question","answer"}] for follow-up questions (optional)
  absent_terms  unanswerable only: words that must NOT occur anywhere in the corpus, so
                the question can't become answerable by accident
  status        "approved" (counted) | "draft" (ignored). Machine-drafted questions stay
                drafts until a human reads them.
  source        "hand" | "synthetic"

validate() is what makes the set trustworthy: it fails on a snippet that isn't in the
corpus, isn't inside a single chunk (so retrieval could never find it), or an
"unanswerable" question whose topic appears in the corpus.
"""
import hashlib
import json
import re
from collections import Counter
from pathlib import Path

from app.eval.metrics import norm
from app.ingestion.chunker import chunk_text

CATEGORIES = {
    "lookup", "paraphrase", "exact_token", "multi_evidence", "cross_doc", "followup", "unanswerable",
}
DEFAULT_GOLDEN = Path(__file__).with_name("golden_set.jsonl")
# golden.py -> eval -> app -> backend -> documind. (Inside the Docker image the corpus isn't
# mounted at this path; pass --corpus explicitly there.)
DEFAULT_CORPUS = Path(__file__).resolve().parents[3] / "data" / "sample_docs" / "fastapi"

_WORD = re.compile(r"[a-z0-9_]+")
_STOP = frozenset("a an the of to in is are be it for on and or how do does what which when why can i you my with by as at from that this".split())


def load(path: Path = DEFAULT_GOLDEN, approved_only: bool = True) -> list[dict]:
    items = []
    with open(path, encoding="utf-8") as f:
        for n, line in enumerate(f, start=1):
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            try:
                item = json.loads(line)
            except json.JSONDecodeError as e:
                raise ValueError(f"{path}:{n}: invalid JSON: {e}") from e
            item.setdefault("status", "approved")
            item.setdefault("source", "hand")
            item.setdefault("key_facts", [])
            item.setdefault("history", [])
            item.setdefault("evidence", [])
            if not approved_only or item["status"] == "approved":
                items.append(item)
    return items


def split_of(item_id: str, test_share: int = 5) -> str:
    """
    Deterministic dev/test split from the id: about 1 in `test_share` questions is
    'test'. Tune prompts, thresholds and k on 'dev'; report on 'test'. The split never
    changes when questions are added, so tuning can't leak into the held-out set.
    """
    return "test" if int(hashlib.sha256(item_id.encode()).hexdigest(), 16) % test_share == 0 else "dev"


def select(items: list[dict], split: str = "all") -> list[dict]:
    return items if split == "all" else [i for i in items if split_of(i["id"]) == split]


def corpus_docs(corpus_dir: Path = DEFAULT_CORPUS) -> dict[str, str]:
    """filename -> raw text for every markdown file in the corpus."""
    return {p.name: p.read_text(encoding="utf-8") for p in sorted(Path(corpus_dir).glob("*.md"))}


def golden_fingerprint(items: list[dict]) -> str:
    return hashlib.sha256(json.dumps(items, sort_keys=True).encode()).hexdigest()[:12]


def corpus_fingerprint(docs: dict[str, str]) -> str:
    h = hashlib.sha256()
    for name in sorted(docs):
        h.update(name.encode())
        h.update(docs[name].encode())
    return h.hexdigest()[:12]


def _content_words(text: str) -> set[str]:
    return {w for w in _WORD.findall(norm(text)) if w not in _STOP and len(w) > 2}


def lexical_overlap(question: str, snippet: str) -> float:
    """Share of the question's content words that also appear in the evidence snippet (0..1)."""
    q = _content_words(question)
    return len(q & _content_words(snippet)) / len(q) if q else 0.0


def validate(items: list[dict], docs: dict[str, str]) -> tuple[list[str], list[str]]:
    """Returns (errors, warnings). Any error means the set must not be used for evaluation."""
    errors: list[str] = []
    warnings: list[str] = []
    chunks_by_doc = {name: [norm(c.content) for c in chunk_text(text, "markdown")] for name, text in docs.items()}
    all_text = norm(" ".join(docs.values()))

    ids = Counter(i.get("id") for i in items)
    for item_id, count in ids.items():
        if count > 1:
            errors.append(f"{item_id}: duplicate id")

    seen_questions: dict[str, str] = {}
    for item in items:
        iid = item.get("id", "<missing id>")
        for field in ("id", "question", "category", "answerable"):
            if field not in item:
                errors.append(f"{iid}: missing field '{field}'")
        if "question" not in item or "category" not in item or "answerable" not in item:
            continue

        q = norm(item["question"])
        if q in seen_questions:
            errors.append(f"{iid}: duplicate question text (same as {seen_questions[q]})")
        seen_questions[q] = iid
        if item["category"] not in CATEGORIES:
            errors.append(f"{iid}: unknown category '{item['category']}'")
        if item["category"] == "unanswerable" and item["answerable"]:
            errors.append(f"{iid}: category 'unanswerable' but answerable=true")
        if item["category"] == "followup" and not item["history"]:
            errors.append(f"{iid}: followup question needs history")

        for turn in item["history"]:
            if not {"question", "answer"} <= set(turn):
                errors.append(f"{iid}: history turns need 'question' and 'answer'")

        if item["answerable"]:
            if not item.get("reference"):
                errors.append(f"{iid}: answerable question needs a reference answer")
            if not item["evidence"]:
                errors.append(f"{iid}: answerable question needs evidence")
            for e in item["evidence"]:
                doc, snippet = e.get("doc"), e.get("snippet", "")
                if doc not in docs:
                    errors.append(f"{iid}: evidence doc '{doc}' is not in the corpus")
                    continue
                s = norm(snippet)
                if len(s) < 20:
                    errors.append(f"{iid}: evidence snippet too short to be specific: {snippet!r}")
                    continue
                if s not in norm(docs[doc]):
                    errors.append(f"{iid}: snippet not found in {doc}: {snippet!r}")
                elif not any(s in c for c in chunks_by_doc[doc]):
                    errors.append(f"{iid}: snippet is split across chunks in {doc} (shorten it): {snippet!r}")
                also = [n for n, t in docs.items() if n != doc and s in norm(t)]
                if also:
                    warnings.append(f"{iid}: snippet also occurs in {also}; gold is ambiguous")
                overlap = lexical_overlap(item["question"], snippet)
                if overlap >= 0.8:
                    warnings.append(f"{iid}: question copies {overlap:.0%} of the snippet's words; keyword search will find it trivially")
            if item["category"] in ("multi_evidence", "cross_doc") and len(item["evidence"]) < 2:
                errors.append(f"{iid}: {item['category']} needs 2+ evidence items")
            if item["category"] == "cross_doc" and len({e.get("doc") for e in item["evidence"]}) < 2:
                errors.append(f"{iid}: cross_doc needs evidence from 2+ different docs")
        else:
            if item["evidence"]:
                errors.append(f"{iid}: unanswerable question must not list evidence")
            if not item.get("absent_terms"):
                errors.append(f"{iid}: unanswerable question needs absent_terms")
            for term in item.get("absent_terms", []):
                if norm(term) in all_text:
                    errors.append(f"{iid}: absent term '{term}' occurs in the corpus; the question may be answerable")

    return errors, warnings


def describe(items: list[dict]) -> str:
    """Human-readable composition, including how few questions each category has."""
    by_cat = Counter(i["category"] for i in items)
    answerable = sum(1 for i in items if i["answerable"])
    splits = Counter(split_of(i["id"]) for i in items)
    lines = [
        f"{len(items)} questions ({answerable} answerable, {len(items) - answerable} unanswerable); "
        f"dev={splits.get('dev', 0)} test={splits.get('test', 0)}"
    ]
    lines += [f"  {cat:15s} {n}" for cat, n in sorted(by_cat.items())]
    small = [c for c, n in by_cat.items() if n < 10]
    if small:
        lines.append(f"  categories under 10 questions are descriptive only, not statistically meaningful: {sorted(small)}")
    return "\n".join(lines)


if __name__ == "__main__":
    import argparse
    import sys

    ap = argparse.ArgumentParser(description="Validate the golden set against the corpus.")
    ap.add_argument("--golden", default=str(DEFAULT_GOLDEN))
    ap.add_argument("--corpus", default=str(DEFAULT_CORPUS))
    ap.add_argument("--include-drafts", action="store_true")
    args = ap.parse_args()

    loaded = load(Path(args.golden), approved_only=not args.include_drafts)
    errs, warns = validate(loaded, corpus_docs(Path(args.corpus)))
    print(describe(loaded))
    for w in warns:
        print("WARNING:", w)
    for e in errs:
        print("ERROR:", e)
    print(f"{len(errs)} error(s), {len(warns)} warning(s)")
    sys.exit(1 if errs else 0)
