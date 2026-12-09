# Claude Code Instructions for ShareRUA

Read and follow [`AGENTS.md`](AGENTS.md) and [`spec/rollout_schema.md`](spec/rollout_schema.md) for all trajectory conversion, validation, `review.html` generation, and PR packaging tasks.

Quick CLI reference:
- Validate converted dataset: `python3 -m sharerua validate <dataset_dir>`
- Build standalone visual viewer: `python3 -m sharerua build-review <dataset_dir> --max-episodes 5`
- Stage PR & HF Dataset Card: `python3 -m sharerua pack-submission <dataset_dir>`
- Rebuild web portal catalog: `python3 -m sharerua build-site`
