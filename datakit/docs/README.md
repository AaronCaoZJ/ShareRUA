# ShareRUA Documentation

Each rule is written in exactly one of these documents. README, AGENTS.md, and the skills link here instead of restating rules.

| Document | Covers |
| --- | --- |
| [data-format.md](data-format.md) | `rollouts.jsonl` layout, source tracks, anti-leakage rule, numeric precision, turn granularity, `<dataset-name>.html` |
| [physical-contract.md](physical-contract.md) | `contract.json`, verifying physical semantics, action space recommendation |
| [collection-policy.md](collection-policy.md) | Wave-1 scale, lanes and coexistence, per-layout caps, train/eval splits, real-robot outcome tiers, benchmark overview |
| [submission.md](submission.md) | `submission.json` and `dataset_meta`, Hugging Face vs Git, packaging and PR, review verdicts, replacements |
| [schemas/](schemas/) | JSON Schemas for `rollouts.jsonl`, `contract.json`, and `submission.json` |
