---
name: maintainer-review-pr
description: Maintainer mode. Audit an incoming ShareRUA Pull Request (contributions/<slug>/), verify the external Hugging Face dataset and <dataset-name>.html, and produce a structured verdict.
---

# Maintainer: Review a Pull Request

Policies being enforced: [submission.md](../../docs/submission.md) (PR scope, verdicts, replacements), [collection-policy.md](../../docs/collection-policy.md) (lanes, caps, splits, tiers), [physical-contract.md](../../docs/physical-contract.md), [data-format.md](../../docs/data-format.md).

## 1. Check PR Scope

Run `git diff --name-status origin/main...HEAD` (or read the PR file list).
- A data PR adds or updates exactly one `contributions/<slug>/` with `submission.json`, `contract.json`, `validation_report.json`, and optional `converter.py` / `README.md`.
- Flag anything else: `.html` / `.zip` / media, changes under `portal/`, `datakit/`, `.github/`, or another contributor's folder.
- A benchmark proposal PR adds exactly one `portal/registry/benchmarks/<id>.json` whose file name equals its `id`, and touches nothing in `contributions/`.

## 2. Run the Automated Audit

```bash
python3 portal/scripts/audit_pr.py contributions/<slug> --verify-hf --verify-content --markdown
# To audit a locally downloaded or reproduced HTML preview:
python3 portal/scripts/audit_pr.py contributions/<slug> --verify-hf --verify-content --review-html "/tmp/<dataset-name>.html" --markdown
```

Read the format tier (`Parquet Standard`, `JSONL Compatible`, or `Custom + Adapter` with required `converter.py`), lane status (`PARALLEL_NON_CONFLICTING` or `POTENTIAL_OVERLAP`), Wave-1 cap projections, HF visibility and SHA256 match (or public repo check for `Custom + Adapter`), the hosted data check (episodes and supervised turns counted on Hugging Face, plus a re-validated random sample), and any errors or warnings.

## 3. Spot-Check by Eye

Open `<dataset-name>.html` and look at 2-3 episodes:
1. **Contract**: frame, units, quaternion order, control mode explicit and plausible; gripper values match what the images show. Custom action spaces are fine if declared truthfully.
2. **Grounding**: images follow the declared camera order; `<think>` (if present) describes what is visible at that step and does not use future knowledge; `cot_source` and `cot_pattern` are honest.
3. **Splits**: nothing from the benchmark's eval split (see its `holdout_rule`) appears in a train split.
4. **Real-robot tiers**: complete vs partial trajectories are labeled consistently with the final frames.

## 4. Write the Verdict & Certify on Merge (One-Step Maintainer Action)

Report:
- **Verdict**: `APPROVE`, `REQUEST_CHANGES`, or `REPLACE` (definitions in [submission.md](../../docs/submission.md#4-review)).
- **Audit summary**: the `audit-pr` output including lane status.
- **Spot-check findings**: concrete observations.

When the maintainer approves (one-step certification before merging):
1. Add `https://huggingface.co/datasets/<hf_dataset_id>` to the official `huggingface.co/shareRUA` Collection.
2. Add an entry for `<slug>` in maintainer-only `portal/registry/verified.json` (leaving `contributions/<slug>/submission.json` untouched so its SHA256 stays immutable):
   ```json
   "<slug>": {
     "in_sharerua_collection": true,
     "verified_at": "YYYY-MM-DD",
     "verified_by": "<maintainer-github>",
     "collection_url": "https://huggingface.co/shareRUA",
     "superseded_by": "",
     "note": "Spot-checked <dataset-name>.html and added to official shareRUA Collection."
   }
   ```
3. Run `python3 portal/tests/test_datakit.py -v` and `python3 portal/scripts/build_site.py` if checking locally, then merge into `main` so GitHub Actions publishes the updated portal. (Future option: automate steps 1-2 via a label-triggered GitHub Action.)

If a confirmed quality issue is later reported in `Dataset Verification` Discussions (e.g. a gripper sign flip or unit caveat awaiting an author fix before any replacement), maintainers may temporarily add an optional `quality_notice` object to that slug in `portal/registry/verified.json`:
```json
"quality_notice": {
  "summary": "Gripper sign caveat under author review; see linked discussion.",
  "discussion_url": "https://github.com/rua-index/ShareRUA/discussions/..."
}
```
Remove `quality_notice` once resolved.

## 5. Replacement PRs

For `contribution_type: "replacement_dataset"` (policy in [submission.md](../../docs/submission.md#5-replacing-an-existing-submission)):

1. **Check the claim**: the `reason` must cite concrete evidence (affected episodes, measured mismatch, failing check), and `quality_issue` must be the root cause. Find the defect in the original `<dataset-name>.html` if you can.
2. **Compare**: run the same audit on the original. The replacement must not regress contract correctness, split isolation, CoT grounding, `cot_source` honesty, or coverage.
3. **Discuss**: post findings in the PR, @-mention the original author, give a stated window (default 7 days), and link the thread in `supersedes.discussion_url`. Silence does not block a decision, but the notification must be visible. Prefer letting the original author fix their own data if they offer.
4. **Decide** and state the evidence you relied on.
5. **When merging a replacement** (maintainer only, one step via `portal/registry/verified.json`):
   - leave the original contributor's `contributions/<old_slug>/` directory untouched;
   - in `portal/registry/verified.json`, set `"superseded_by": "<new_slug>"` and `"in_sharerua_collection": false` on `<old_slug>`, and add the new `<new_slug>` entry with `"in_sharerua_collection": true`;
   - remove the old dataset from the HF Collection (leaving its HF repo online) and add the new dataset to the Collection;
   - confirm the old entry still shows on the Contributors Wall, marked as replaced.

A contributor's PR must never write into another contributor's folder.
