# Coding Agent Instructions for ShareRUA

Read and follow [`AGENTS.md`](AGENTS.md), [`spec/rollout_schema.md`](spec/rollout_schema.md), and [`spec/wave1_collection_guide.md`](spec/wave1_collection_guide.md) for all trajectory conversion, validation, `review.html` generation, PR packaging, and maintainer audit tasks.

Quick CLI reference (works directly from repo root with `python3 -m sharerua`, zero mandatory dependencies):
- Validate converted dataset: `python3 -m sharerua validate workspace/<slug>`
- Build standalone visual viewer: `python3 -m sharerua build-review workspace/<slug> --max-episodes 5`
- Stage PR, HF Dataset Card & PR checklist: `python3 -m sharerua pack-submission workspace/<slug>`
- Audit a PR directory (maintainer/preflight): `python3 -m sharerua audit-pr contributions/<slug> --verify-hf --markdown`
- Rebuild web portal catalog: `python3 -m sharerua build-site`
