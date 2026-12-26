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
2. **Maintainer PR review & HF patrol**
   - When: asked to review or audit a PR or a `contributions/<slug>/` folder.
   - Do: follow [`datakit/skills/maintainer-review-pr/SKILL.md`](datakit/skills/maintainer-review-pr/SKILL.md).
   - When: asked to patrol merged datasets against live Hugging Face repos or sync upstream HF updates (`hf_revision` / shard SHA256 drift).
   - Do: follow [`datakit/skills/maintainer-hf-patrol/SKILL.md`](datakit/skills/maintainer-hf-patrol/SKILL.md).
3. **Repo / portal development**
   - When: explicitly asked to change `portal/`, `datakit/`, or `.github/`.
   - Do: make targeted changes, run `python3 portal/tests/test_datakit.py -v`, and preview the portal with `python3 portal/scripts/build_site.py` followed by `python3 -m http.server -d portal/site`.

---

## Agent Behavior Rules

- In contributor work, write only to `workspace/<slug>/` (untracked) and the staged `contributions/<slug>/`. Never edit `portal/`, `datakit/`, `.github/`, or another contributor's folder.
- **Format tiers (recommended, not forced)**: ShareRUA recommends unified Hugging Face native Parquet shards (`data/*.parquet`, `Parquet Standard`), accepts `rollouts.jsonl + frames/` (`JSONL Compatible`, `--format legacy_jsonl`), and supports zero-reupload indexing for existing custom Hugging Face repos (`Custom + Adapter`, `--format custom_adapter` with `contract.json` + sample preview + reproducible `converter.py`). Always inspect first, explain why unified Parquet is recommended, and let the contributor choose rather than forcing a re-upload.
- **Front-load decisions, minimize mid-run interruptions, always confirm before formal PR (flexible, not rigid)**: Probe the source files / Hugging Face repo first, pre-fill sensible defaults, and batch the main upfront decisions (physical contract, format tier, attribution, and optional HF upload plan) into one concise confirmation so conversion and packing run smoothly without repeated mid-way stops. Only pause mid-conversion when genuinely needed (e.g. a quick 2-3 episode HTML check for a brand-new converter from unfamiliar raw data, or an unexpected discrepancy/failure). Before opening a formal PR (and before uploading/overwriting on Hugging Face if not already approved), always present a concise final summary (actual counts, shards/size, validation status, preview link, target HF/PR files) and get the user's explicit confirmation.
- Never upload to Hugging Face, overwrite a remote repo, push, or open a PR without the user's explicit permission.
- **Dataset cards, portal copy, and contributor attribution**: No rigid `README.md` template is forced (`pack_submission.py` generates a clean default, and `--keep-readme` keeps an author's custom `README.md`). Open directly with plain-language **data source** and **data status** (robot/environment, task, scale, split, format, how to load). Never put defensive disclaimers, compliance hedges, or internal audit/coverage jargon (`覆盖 X/Y`, `下载量不影响积分`, etc.) on public pages or at the top of cards. Keep `contributors[].name` concise (one person or a short team name) and `contributors[].affiliation` to **one** concise primary institution (for multi-institution papers/teams, use only the first author's first institution—never multi-author lists, multi-university strings, or dataset names; see `datakit/docs/submission.md`).
- Never leave placeholders (`TODO`, `<your-hf-org>`) in `submission.json`.

## Required Reading Before Converting

| Topic | Document |
| --- | --- |
| `rollouts.jsonl`, anti-leakage, precision, turn granularity | [datakit/docs/data-format.md](datakit/docs/data-format.md) |
| `contract.json`, physical semantics, action space | [datakit/docs/physical-contract.md](datakit/docs/physical-contract.md) |
| Lanes, per-layout caps, train/eval, real-robot tiers | [datakit/docs/collection-policy.md](datakit/docs/collection-policy.md) |
| `submission.json`, Hugging Face vs Git, PR, replacements | [datakit/docs/submission.md](datakit/docs/submission.md) |
| Transparent credit, ranking, and Technical Report co-authorship | [datakit/docs/credit-and-ranking.md](datakit/docs/credit-and-ranking.md) |
| Benchmark list and per-benchmark rules | [portal/registry/benchmarks/](portal/registry/benchmarks/) |

## Skills

- [`datakit/skills/share-concierge`](datakit/skills/share-concierge/SKILL.md): default contributor flow
- [`datakit/skills/1-inspect-contract`](datakit/skills/1-inspect-contract/SKILL.md): probe source, draft contract
- [`datakit/skills/2-convert-rollouts`](datakit/skills/2-convert-rollouts/SKILL.md): write the converter, avoid pitfalls
- [`datakit/skills/3-keyframe-rationale`](datakit/skills/3-keyframe-rationale/SKILL.md): optional grounded `<think>`
- [`datakit/skills/4-setup-hf-repo`](datakit/skills/4-setup-hf-repo/SKILL.md): first-time Hugging Face account, token, repo creation, and upload guide
- [`datakit/skills/maintainer-review-pr`](datakit/skills/maintainer-review-pr/SKILL.md): maintainer PR audit
- [`datakit/skills/maintainer-hf-patrol`](datakit/skills/maintainer-hf-patrol/SKILL.md): manual HF remote health patrol & `hf_revision` sync

## Scripts (Python 3.9+ stdlib; optional `pip install Pillow pyarrow` for image downscaling & HF Parquet sharding)

```bash
python3 datakit/scripts/validate.py workspace/<slug>
python3 datakit/scripts/build_review.py workspace/<slug> --max-episodes 5
python3 datakit/scripts/pack_submission.py workspace/<slug>
python3 datakit/scripts/unpack_parquet.py /path/to/hf_repo --out /path/to/unpacked
python3 portal/scripts/audit_pr.py contributions/<slug> --verify-hf --verify-content --markdown
python3 portal/scripts/hf_health_patrol.py --markdown
python3 portal/scripts/build_site.py
```
