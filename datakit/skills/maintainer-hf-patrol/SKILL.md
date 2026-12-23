---
name: maintainer-hf-patrol
description: Maintainer mode. Manually patrol merged ShareRUA contributions against live Hugging Face repos, triage upstream updates or drift, and sync hf_revision + shard SHA256 receipts cleanly without breaking GitHub Pages.
---

# Maintainer: HF Remote Health Patrol & Receipt Sync

ShareRUA hosts full datasets in each contributor's own Hugging Face repository, so authors legitimately push updates (fixing divergent rollouts, updating dataset cards, adding episodes) after their PR is merged.

Because `main` GitHub Pages builds run local deterministic checks only, remote HF health is patrolled on demand via this skill (or via the manual `.github/workflows/hf_health_patrol.yml` workflow).

## 1. Run the Patrol

Run across all merged contributions (or a single `--slug`):

```bash
python3 portal/scripts/hf_health_patrol.py --markdown
# Optional: include internal pre-launch private staging repos using HF_TOKEN
SHARERUA_ALLOW_PRIVATE_HF=1 python3 portal/scripts/hf_health_patrol.py --markdown
# Single dataset:
python3 portal/scripts/hf_health_patrol.py --slug <slug> --markdown
```

You can also trigger the GitHub Actions patrol manually without running locally:

```bash
gh workflow run hf_health_patrol.yml --repo rua-index/ShareRUA
```

## 2. Triage Every Non-`SYNCED` Dataset

| State | Meaning | Recommended Maintainer Action |
| --- | --- | --- |
| `SYNCED` | Verified at pinned `hf_revision` (or `main`), no upstream drift | No action needed |
| `UPSTREAM_UPDATED` | Pinned `hf_revision` still verifies `PASS`, and HF `main` has newer commits | Inspect recent HF commits; optionally sync if the update improves quality |
| `DRIFTED` | Unpinned `main` (or rewritten shards) differs from `validation_report.json` SHA256s | Inspect HF commit history (`api/datasets/<hf_id>/commits/main`) to verify it is a legitimate author fix vs. unintended corruption |
| `UNREACHABLE` | Repo deleted, renamed, made private, or preview HTML missing | Contact the contributor or add a `quality_notice` in `portal/registry/verified.json` |
| `LOCAL_ERROR` | Local schema/contract/submission failure | Fix metadata regression directly |

## 3. Lightweight Sync for Legitimate Upstream Fixes

Only sync in-place when the upstream change is a **minor fix or cleanup** (e.g., removing divergent trajectories, updating preview HTML/README, fixing metadata) that preserves the same dataset identity and physical contract. For breaking schema changes or competing re-conversions, use the `replacement_dataset` / `supersedes` workflow instead.

Always confirm with the maintainer before modifying `contributions/<slug>/`:

1. Sync `submission.json -> hf_revision` (exact 40-char HF commit SHA) and refresh LFS SHA256s in `validation_report.json`:
   ```bash
   python3 portal/scripts/hf_health_patrol.py --sync <slug>
   # Or pin to a specific commit SHA:
   python3 portal/scripts/hf_health_patrol.py --sync <slug> --revision <40-char-sha>
   ```
2. If the upstream commit added or removed episodes, check the changed shard row counts (e.g., via Parquet metadata) and update `validation_report.json -> stats.episodes` (and per-shard `episodes` if recorded) so portal telemetry stays accurate.
3. Verify the synced contribution passes strict remote audit (it also reports the actual episode and supervised-turn counts if `stats` is stale):
   ```bash
   python3 portal/scripts/audit_pr.py contributions/<slug> --verify-hf --verify-content --markdown
   ```
4. Run `python3 portal/tests/test_datakit.py -v` and `python3 portal/scripts/build_site.py`, then review `git diff contributions/<slug>/` before committing or opening a sync PR.
