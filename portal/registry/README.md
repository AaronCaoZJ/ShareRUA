# Benchmark Registry

The registry lists the benchmarks and real-robot tracks that ShareRUA actively collects. It drives the Wishlist on the web portal (`python3 portal/scripts/build_site.py`) and the Wave-1 quota checks in `python3 portal/scripts/audit_pr.py`.

```text
registry/
├── index.json              # Global settings: Wave-1 policy, ecosystem links, public sources, display order
├── verified.json           # Maintainer-only official certification & HF Collection status (never edited by data PRs)
├── teams.json              # Optional team member rosters shown inside Contributors Wall detail modals
└── benchmarks/<id>.json    # One file per benchmark; the file name must equal its "id"
```

## Team Member Rosters (`teams.json`)

`registry/teams.json` maps collective team names (such as `"ShareRUA Maintainers"` or lab teams) to their individual members (`name`, optional `github`, `hf`, `role`). During `build_site.py`, entries here are merged and deduplicated with any optional `contributors[].members` arrays declared in `contributions/*/submission.json`, and displayed inside the Contributors Wall detail modal without cluttering the main leaderboard table. Any team may open a lightweight PR updating `teams.json` (or `contributors[].members` in their `submission.json`) to add or edit member names and links.

## Official Certification (`verified.json`)

`registry/verified.json` is maintained exclusively by ShareRUA maintainers. Contributors never edit it and never set `in_sharerua_collection` or `superseded_by` in `submission.json`. When a maintainer approves a PR, they add the dataset to the official Hugging Face `shareRUA` Collection and record its `slug` in `registry/verified.json` in one step before merging.

## Contributing data to an unlisted benchmark

You do not need to touch this folder. Set `benchmark_id: "custom_<name>"` in your `submission.json`.

## Proposing a new benchmark

Open a separate PR that adds a single `registry/benchmarks/<id>.json` (copy an existing file as a template). It does not need to edit `index.json`: files not listed in `benchmark_order` are appended alphabetically. Maintainers may add it to `benchmark_order` later to control display order.
