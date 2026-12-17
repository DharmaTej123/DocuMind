Committed evaluation baselines used by the CI gate (python -m app.eval.compare --gate).

There is NO baseline yet. Create one deliberately after a run you have reviewed:

    python -m app.eval.retrieval_eval --split dev --name baseline --out eval_runs/baseline.json
    python -m app.eval.compare --write-baseline app/eval/baselines/retrieval_dev.json --candidate eval_runs/baseline.json

A baseline is only comparable to runs with the same golden set, corpus and embedding model (the gate refuses otherwise).
Regenerate it, in its own reviewed commit, whenever you intentionally change any of those.

