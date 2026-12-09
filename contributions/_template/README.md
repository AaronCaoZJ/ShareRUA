# ShareRUA Contribution Directory Template

Do **not** commit multi-gigabyte `frames/`, `.mp4`, `.parquet`, or `.tar` media files into Git.

Instead:
1. Convert and validate your dataset locally in an untracked folder (e.g. `workspace/<slug>/`).
2. Run `python3 -m sharerua pack-submission workspace/<slug>`.
   This automatically creates `contributions/<slug>/` with:
   - `submission.json` (metadata, contributor attribution, Hugging Face dataset repo ID, holdout statement)
   - `contract.json` (physical camera, state, and action semantics)
   - `validation_report.json` (`status: "PASS"` cryptographic receipt)
   - `review.html` (standalone offline viewer with up to 5 sampled trajectories)
   - `converter.py` (optional reproducible conversion script)
3. Upload the full dataset folder to Hugging Face and open a Pull Request adding `contributions/<slug>/`.
