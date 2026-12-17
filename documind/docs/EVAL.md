# Evaluation

## Status in one paragraph

Before this rewrite the evaluation could not support any claim. It had 4 questions, about
the project's own study plan rather than the corpus the system serves, no retrieval metrics,
a scorer that had never run (and could not have: it crashed on a wrong dict key and passed a
raw `voyageai.Client` where RAGAS needs a LangChain `Embeddings` object), and an unvalidated
LLM judge. **No RAGAS number, and no before/after number for hybrid search, the reranker or
the metadata prefix, has ever been produced.** The improvements made to the pipeline were
motivated by individual failing questions and are *unproven* until the ablation below is run.
This document describes the harness that now exists, what has been verified about it, and
what still has not been done.

**Verified here (no API keys available):** the metric math against hand-computed values, the
statistics, the golden-set validator (it catches 15 injected defects), the gate logic, the
cache, and the whole harness end to end on the real corpus with fake embeddings and a fake
Chroma (61 tests). **Not verified:** any real-model run. There are no real retrieval numbers,
no baseline, no human-labelled judge sample, and the GitHub workflow has never executed.

## 1. What can n = 4 tell you? What are the intervals?

Nothing useful. 95% Wilson interval for "k correct out of n":

| result | interval |
|---|---|
| 4/4 | **51% to 100%** |
| 3/4 | 30% to 95% |
| 34/42 (81%) | 67% to 90% (±12 points) |
| 160/200 (80%) | 74% to 85% (±5.5 points) |
| 800/1000 (80%) | 77% to 82% (±2.5 points) |

Comparing two configurations is a *paired* test (same questions under both). The smallest true
improvement detectable at 80% power and α = 0.05, as a function of how many questions change
outcome between the two runs (the "flip share"; the standard deviation of the per-question
differences is about √flip):

| questions | flip 10% | flip 20% | flip 30% |
|---|---|---|---|
| 4 | 0.44 | 0.63 | 0.77 |
| **42** (current set) | 0.14 | **0.19** | 0.24 |
| 100 | 0.09 | 0.13 | 0.15 |
| 200 | 0.06 | 0.09 | 0.11 |
| 1000 | 0.03 | 0.04 | 0.05 |

Reading it: with the 42 answerable questions here, only a gain of roughly **19 percentage
points** is reliably visible. Detecting a 5-point gain needs about **630 questions**; a 10-point
gain about 160. So "no detectable change" from this set is weak evidence a change is useless;
it only means this set cannot see it. Questions from the same document are correlated, which
makes every interval here somewhat too narrow.

Every number the harness prints carries a 95% bootstrap interval, and every before/after claim
is a paired bootstrap on the per-question differences (`app/eval/stats.py`).

## 2. What were the RAGAS numbers, and what did each change do to them?

**There are none.** The answer to "what was the number before and after hybrid search, the
reranker and metadata prefixing" is that it was never measured, so those claims are unproven.
What exists instead is a one-command ablation that produces exactly that table:

```bash
cd backend
python -m app.eval.ablate --split dev        # needs VOYAGEAI_API_KEY, COHERE_API_KEY, ANTHROPIC_API_KEY
```

It runs a ladder where each step adds one thing and is compared with the previous step, paired,
on the same questions:

| step | adds |
|---|---|
| 1 naive | vector search only, no rerank, bare chunks |
| 2 + hybrid | BM25 keyword search fused by reciprocal rank |
| 3 + rerank | Cohere cross-encoder |
| 4 + filename prefix | chunk prefixed with its filename |
| 5 + doc metadata | prefix adds LLM-extracted subject / kind / topics |
| 6 + query rewrite | LLM query rewrite and follow-up resolution |

Output: `eval_runs/ablation/<time>/ablation.md` with each step's metrics and 95% intervals, the
change from the previous step, a verdict (`better` / `WORSE` / `no detectable change`), and a
power note. Honest expectation: with 42 questions, large effects (hybrid on exact-token
questions, reranking) may show; the metadata prefix probably will not, and that would be a
statement about the set's power, not about the prefix.

The ablation measures **retrieval**. Generation-side effects (does the answer improve?) need
`collect.py` and `score.py` (section 5) and are noisier.

## 3. The judge: biases, and whether it was checked against humans

RAGAS faithfulness, answer relevancy, context precision and context recall are produced by an
LLM (Groq llama-3.3-70b-versatile here). **It has not been spot-checked against human labels.**
Known weaknesses of LLM judges, all of which apply:

- **Verbosity bias:** longer, more fluent answers score higher regardless of correctness.
- **Leniency:** plausible-sounding claims the context doesn't support are often accepted. The
  dangerous error is a faithful score on an unfaithful answer (false accept).
- **Claim decomposition:** faithfulness depends on the judge splitting the answer into claims
  correctly; failures return NaN or skew scores.
- **Non-determinism:** the same input can score differently on a rerun, even at temperature 0.
- **Reference sensitivity:** `context_recall` is only as good as the human reference answer.
- **Family effects:** judge and generator from different families (Llama judging Claude) avoids
  self-preference, but does not guarantee fairness.
- **Prefix text:** contexts passed to the judge start with `[file | kind | subject | ...]`.

What now exists to close the loop (`app/eval/judge_check.py`, never yet run on real labels):

```bash
python judge_check.py export --scored eval_runs/generation_scored.json --n 40 --sheet labels.csv --key key.json
# a person fills human_faithful / human_relevant with 1 or 0 (judge scores are withheld, so they can't anchor you)
python judge_check.py agree --sheet labels_filled.csv --key key.json --scored eval_runs/generation_scored.json
```

It reports accuracy with a Wilson interval, Cohen's kappa, a confusion matrix, the false-accept
rate, and the rank correlation between answer length and judge score (a length-bias check).
Rule: kappa below 0.4 means do not make decisions on that judge; 0.4 to 0.6 means use with
caution and never as the only gate. `score.py --repeats N` measures the judge's own run-to-run
noise. Until a kappa exists for this setup, **every RAGAS number carries
`validated_against_humans: false`** in its output file.

Because of this, RAGAS is *not* used for gating. The gate uses retrieval metrics, which need no
judge, plus deterministic generation checks (section 5).

## 4. Building a 200-question golden set and catching regressions in CI

**What exists.** `app/eval/golden_set.jsonl`: 48 questions (42 answerable, 6 unanswerable) written
from the FastAPI corpus, each with a human-written reference and **verbatim evidence snippets**.
`python -m app.eval.golden` validates every snippet against the real documents and against the
real chunker (a snippet that spans two chunks can never be retrieved, so it is rejected), checks
that "unanswerable" questions really have no answer in the corpus (`absent_terms`), flags
questions that copy their snippet's wording (they flatter keyword search), and reports
categories too small to read. Categories: lookup 23, exact_token 5, paraphrase 5, multi_evidence
3, cross_doc 3, followup 3, unanswerable 6. All but lookup are under 10 and are **descriptive
only**. A deterministic dev/test split (37 / 11, by hash of the id) never changes as questions
are added: tune on dev, report once on test.

**How to get to 200** (not built beyond the format and validator):

1. **Source.** Stratify by document and category. Target roughly 15% unanswerable, 10-15%
   follow-ups (with history), 15% multi-evidence/cross-document, 15% paraphrase (questions that
   avoid the document's vocabulary), 10% exact-token, the rest single-fact lookups. Add real user
   questions from the query log once there are users (with consent), plus adversarial and
   prompt-injection cases.
2. **Draft with an LLM, approve by a human.** Have a model propose question + snippet pairs from
   chunks, saved as `status: "draft"`, `source: "synthetic"`. Drafts are ignored by every tool
   until a person reads the question, the snippet and the reference and flips them to
   `approved`. Synthetic questions skew easy and echo the source wording, which is why the overlap
   warning exists. The draft generator is **not built**.
3. **Quality control.** Two people independently label a 30-question subset and compute kappa.
   Re-run `python -m app.eval.golden` on every change (CI does).
4. **Hygiene.** Never tune prompts, thresholds or `k` on the test split; never paste golden
   questions into prompts or few-shot examples. Ids are never reused. Questions are never deleted
   silently; retire by setting `status` to something other than `approved`.
5. **Size honestly.** 200 questions give about ±5.5 points on a proportion and detect a ~9-point
   paired change. For smaller effects you need 600+; report the interval, not just the mean.

**CI** (`.github/workflows/eval.yml`, never yet run on GitHub):

| tier | trigger | cost | what it does |
|---|---|---|---|
| tooling | every PR touching the backend | no secrets, no API calls | validates the golden set against the corpus; runs the 61 eval-tooling tests |
| retrieval | nightly, manual, or PR label `run-eval` | real API calls (cached) | runs `retrieval_eval` on dev, then `compare --gate` against the committed baseline |

The gate (`python -m app.eval.compare --gate`) is built to avoid both flaky failures and silent
decay. It **fails** only if a metric is both *materially* worse (default: drops by at least 0.05)
*and* *significantly* worse (paired-bootstrap interval excludes zero), or falls below an absolute
floor. A material drop inside the noise only **warns**. It refuses to compare runs with
different golden sets, corpora or embedding models (regenerate the baseline instead). Every line
prints the smallest drop the set could even detect, so a green gate is never mistaken for proof
of no regression. Paid calls (embeddings, rerank, LLM) are cached on disk and keyed on the model,
so a rerun is exactly reproducible and CI only pays for what changed.

**Prerequisite before CI can pass:** `backend/uv.lock` is stale. `pdfplumber`, `rapidocr` and
`langchain-anthropic` were added to `pyproject.toml` after the lockfile was last generated, and
the workflow uses `uv sync --locked`, which fails loudly on a stale lock. Run `uv lock` in
`backend/` (needs network) and commit it.

**Not done:** there is no baseline file (`app/eval/baselines/` is empty on purpose; create one
from a reviewed run, in its own commit). The floors in the gate defaults (0.60 and 0.45) are
placeholders, not measured values; set them from the first real run minus a margin.

## 5. Retrieval metrics versus generation metrics

They fail for different reasons, so they are measured separately.

**Retrieval** (`retrieval_eval.py`; needs gold evidence, no LLM judge). Computed at two stages:
`cand_*` (the retriever's first-pass top 8) and `ctx_*` (the final 3 chunks the model sees):

| metric | meaning |
|---|---|
| hit@k | any of the top k contains the gold evidence |
| recall@k | share of the question's evidence items found in the top k |
| MRR | 1 / rank of the first relevant chunk |
| nDCG@k | rewards putting relevant chunks higher; ideal length uses the real number of relevant chunks in the index |

`ctx_recall@3` is the ceiling on answer quality: the model cannot use text it never received.
Comparing `cand_` with `ctx_` separates "retrieval missed it" from "the reranker dropped it".
Relevance is decided by matching the gold snippet inside chunk text, not by chunk id, so results
survive re-chunking. The set of gold snippets that match no indexed chunk is reported.

**Generation**, no judge needed (`collect.py`):
`correct_refusal` (declined an unanswerable question), `false_refusal` (declined an answerable
one), `key_fact_coverage` (required substrings present), `citation_valid` (`[n]` points at a chunk
that exists), and `ctx_recall@3` so a bad answer can be attributed to retrieval or to the model.
Refusal rates get Wilson intervals.

**Generation, LLM-judged** (`score.py`, separate venv): the four RAGAS metrics, with intervals,
optional repeats, and the unvalidated-judge warning stamped into the output.

Before this rewrite only the LLM-judged generation metrics were planned and **no retrieval metric
was tracked.**

## 6. Running it

```bash
cd backend
python -m app.eval.golden                                   # validate the set (no keys)
python -m pytest tests -q                                   # tooling tests (no keys)

python -m app.eval.retrieval_eval --split dev --name base --out eval_runs/base.json
python -m app.eval.ablate --split dev                       # the before/after table
python -m app.eval.compare eval_runs/a.json eval_runs/b.json

python -m app.eval.collect --split dev --out eval_runs/generation.json
# in the RAGAS venv (pip install -r app/eval/requirements-eval.txt; needs GROQ_API_KEY, VOYAGEAI_API_KEY):
python app/eval/score.py --in eval_runs/generation.json --out eval_runs/generation_scored.json --repeats 3
python app/eval/judge_check.py export --scored eval_runs/generation_scored.json
```

`--split dev` while tuning; `--split test` once, for the number you report. `--no-cache` measures
real behaviour; `--rerank-interval 6.5` keeps a Cohere trial key under its rate limit.
Evaluation always uses an isolated Chroma index and a fixed user id, so it never touches your
uploaded documents or Postgres.

Why two venvs for generation: RAGAS needs an old `langchain-core` (<1) that conflicts with
langgraph's (>=1.4). `score.py` imports nothing from `app`. Note that `backend/pyproject.toml`
still lists `ragas>=0.4.3` as a main dependency, which contradicts this; it should be removed
from the app environment (needs a lockfile refresh).

## 7. Limits of this harness

- Retrieval numbers are measured on **Chroma over the FastAPI documentation**. Production
  defaults to pgvector, and your real documents are PDFs with tables and scans. Neither the
  OCR/table path nor pgvector is covered. Build a golden set from your own documents before
  claiming anything about them.
- Lexical gold matching assumes the answer-bearing sentence lies inside one chunk; the validator
  enforces it, which also biases the set toward single-chunk answers.
- `key_fact_coverage` is a substring check. It misses correct paraphrases and passes lucky
  mentions, and negations ("does not include") can fool it. It is a cheap floor, not a grade.
- Questions from one document are correlated, so intervals are optimistic.
- 42 answerable questions detect only large effects (section 1).
- No real run, baseline, judge-human agreement or CI execution has happened yet.
