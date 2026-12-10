# ShareRUA Instructions for Coding Agents

This repository has two parts:
1. **Data-sharing toolkit (contributors)**: `skills/`, `docs/`, `sharerua/`, `examples/`, local `workspace/`, and `contributions/<slug>/`.
2. **Community portal and CI (maintainers)**: `site/`, `registry/`, `.github/`, `tests/`.

All data rules live in [`docs/`](docs/README.md). Read the relevant document; do not restate or invent rules.

---

## Pick a Mode

1. **Guided Share Concierge (default)**
   - When: the user greets you, asks how to use the repo, or wants to share trajectories.
   - Do: follow [`skills/share-concierge/SKILL.md`](skills/share-concierge/SKILL.md).
2. **Maintainer PR review**
   - When: asked to review or audit a PR or a `contributions/<slug>/` folder.
   - Do: follow [`skills/maintainer-review-pr/SKILL.md`](skills/maintainer-review-pr/SKILL.md).
3. **Repo / portal development**
   - When: explicitly asked to change `site/`, `registry/`, `sharerua/`, `docs/`, or `.github/`.
   - Do: make targeted changes, run `python3 -m unittest discover -s tests -v`, and preview the portal with `python3 -m sharerua build-site` followed by `python3 -m http.server -d site`.

---

## Agent Behavior Rules

- In contributor work, write only to `workspace/<slug>/` (untracked) and the staged `contributions/<slug>/`. Never edit `site/`, `registry/`, `sharerua/`, `docs/`, `.github/`, or another contributor's folder.
- Confirm the physical contract and attribution with the user before writing conversion code, and confirm a 2-3 episode `review.html` sample before bulk conversion.
- Never upload to Hugging Face, push, or open a PR without the user's explicit permission.
- Never leave placeholders (`TODO`, `<your-hf-org>`) in `submission.json`.

## Required Reading Before Converting

| Topic | Document |
| --- | --- |
| `rollouts.jsonl`, anti-leakage, precision, turn granularity | [docs/data-format.md](docs/data-format.md) |
| `contract.json`, physical semantics, action space | [docs/physical-contract.md](docs/physical-contract.md) |
| Lanes, per-layout caps, train/eval, real-robot tiers | [docs/collection-policy.md](docs/collection-policy.md) |
| `submission.json`, Hugging Face vs Git, PR, replacements | [docs/submission.md](docs/submission.md) |
| Benchmark list and per-benchmark rules | [registry/benchmarks/](registry/benchmarks/) |

## Skills

- [`skills/share-concierge`](skills/share-concierge/SKILL.md): default contributor flow
- [`skills/1-inspect-contract`](skills/1-inspect-contract/SKILL.md): probe source, draft contract
- [`skills/2-convert-rollouts`](skills/2-convert-rollouts/SKILL.md): write the converter, avoid pitfalls
- [`skills/3-keyframe-rationale`](skills/3-keyframe-rationale/SKILL.md): optional grounded `<think>`
- [`skills/maintainer-review-pr`](skills/maintainer-review-pr/SKILL.md): maintainer PR audit

## CLI (Python 3.9+ stdlib, no required dependencies)

```bash
python3 -m sharerua validate workspace/<slug>
python3 -m sharerua build-review workspace/<slug> --max-episodes 5
python3 -m sharerua pack-submission workspace/<slug>
python3 -m sharerua audit-pr contributions/<slug> --verify-hf --markdown
python3 -m sharerua build-site
```
