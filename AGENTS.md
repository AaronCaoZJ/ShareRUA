# ShareRUA Instructions for Coding Agents

This repository has two parts:
1. **Contributor kit (`datakit/` + `contributions/`)**: `datakit/scripts/`, `datakit/docs/`, `datakit/skills/`, `datakit/examples/`, local `workspace/`, and `contributions/<slug>/`.
2. **Community portal and CI (`portal/` + `.github/`)**: `portal/site/`, `portal/registry/`, `portal/scripts/`, `portal/org-home/`, `portal/tests/`, and `.github/`.

All data rules live in [`datakit/docs/`](datakit/docs/README.md). Read the relevant document; do not restate or invent rules.

---

## Pick a Mode

1. **Guided Share Concierge (default)**
   - When: the user greets you, asks how to use the repo, or wants to share trajectories.
   - Do: follow [`datakit/skills/share-concierge/SKILL.md`](datakit/skills/share-concierge/SKILL.md).
2. **Maintainer PR review**
   - When: asked to review or audit a PR or a `contributions/<slug>/` folder.
   - Do: follow [`datakit/skills/maintainer-review-pr/SKILL.md`](datakit/skills/maintainer-review-pr/SKILL.md).
3. **Repo / portal development**
   - When: explicitly asked to change `portal/`, `datakit/`, or `.github/`.
   - Do: make targeted changes, run `python3 portal/tests/test_datakit.py -v`, and preview the portal with `python3 portal/scripts/build_site.py` followed by `python3 -m http.server -d portal/site`.

---

## Agent Behavior Rules

- In contributor work, write only to `workspace/<slug>/` (untracked) and the staged `contributions/<slug>/`. Never edit `portal/`, `datakit/`, `.github/`, or another contributor's folder.
- Confirm the physical contract and attribution with the user before writing conversion code, and confirm a 2-3 episode HTML preview before bulk conversion.
- Never upload to Hugging Face, push, or open a PR without the user's explicit permission.
- Never leave placeholders (`TODO`, `<your-hf-org>`) in `submission.json`.

## Required Reading Before Converting

| Topic | Document |
| --- | --- |
| `rollouts.jsonl`, anti-leakage, precision, turn granularity | [datakit/docs/data-format.md](datakit/docs/data-format.md) |
| `contract.json`, physical semantics, action space | [datakit/docs/physical-contract.md](datakit/docs/physical-contract.md) |
| Lanes, per-layout caps, train/eval, real-robot tiers | [datakit/docs/collection-policy.md](datakit/docs/collection-policy.md) |
| `submission.json`, Hugging Face vs Git, PR, replacements | [datakit/docs/submission.md](datakit/docs/submission.md) |
| Benchmark list and per-benchmark rules | [portal/registry/benchmarks/](portal/registry/benchmarks/) |

## Skills

- [`datakit/skills/share-concierge`](datakit/skills/share-concierge/SKILL.md): default contributor flow
- [`datakit/skills/1-inspect-contract`](datakit/skills/1-inspect-contract/SKILL.md): probe source, draft contract
- [`datakit/skills/2-convert-rollouts`](datakit/skills/2-convert-rollouts/SKILL.md): write the converter, avoid pitfalls
- [`datakit/skills/3-keyframe-rationale`](datakit/skills/3-keyframe-rationale/SKILL.md): optional grounded `<think>`
- [`datakit/skills/maintainer-review-pr`](datakit/skills/maintainer-review-pr/SKILL.md): maintainer PR audit

## Scripts (Python 3.9+ stdlib, run directly from repo root — no install required)

```bash
python3 datakit/scripts/validate.py workspace/<slug>
python3 datakit/scripts/build_review.py workspace/<slug> --max-episodes 5
python3 datakit/scripts/pack_submission.py workspace/<slug>
python3 portal/scripts/audit_pr.py contributions/<slug> --verify-hf --markdown
python3 portal/scripts/build_site.py
```
