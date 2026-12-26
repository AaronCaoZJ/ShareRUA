---
name: 4-setup-hf-repo
description: Step 4 (onboarding helper). Guide a contributor who does not yet have a Hugging Face account, CLI login, or dataset repository to set up their own HF namespace, authenticate safely, create the dataset repo, upload packed ShareRUA files, and pin hf_revision.
---

# Step 4: Set Up Your Own Hugging Face Space & Dataset Repo

Use this skill whenever a contributor says they do not have a Hugging Face account/repo yet, `hf auth whoami` is not logged in, or an upload fails due to authentication, permissions, or network setup.

**Why self-hosted on your own HF account/org?** ShareRUA indexes your dataset while keeping **100% ownership, downloads, likes, and citations** under your own Hugging Face account or lab organization. Free accounts include public dataset hosting with Git LFS / Xet storage.

Rules: [submission.md](../../docs/submission.md). **Never create a remote repo, upload data, or change visibility without the contributor's explicit permission.**

---

## 1. Probe Local CLI & Network First (Before Asking the User to Click)

Run a quick read-only check so you only guide the user through what is actually missing:

```bash
python3 -c "import huggingface_hub; print(huggingface_hub.__version__)" 2>/dev/null || echo "missing huggingface_hub"
command -v hf || command -v huggingface-cli || echo "missing hf cli"
hf auth whoami 2>/dev/null || huggingface-cli whoami 2>/dev/null || echo "not logged in"
curl -sI --max-time 8 https://huggingface.co/api/whoami-v2 | head -n 1 || echo "hf unreachable"
```

- If `huggingface_hub` / `hf` is missing or outdated, guide the user to install/upgrade it:
  ```bash
  pip install -U huggingface_hub
  ```
- If `https://huggingface.co` times out (common in some campus/corporate networks), explain plainly that **uploading** requires reaching `huggingface.co` directly or through an HTTP/SOCKS proxy (`export HTTPS_PROXY=...`); read-only mirrors such as `hf-mirror.com` cannot host write uploads.

---

## 2. Create a Free Hugging Face Account (and Optional Lab Org)

If the user does not yet have a Hugging Face account, walk them through these two quick steps in a browser (takes ~2 minutes):

1. **Sign up**: Open `https://huggingface.co/join`, create a free account, and verify the email address (email verification is required before creating repos).
2. **Choose the namespace (`<owner>/<dataset-name>`)**:
   - **Personal account** (`<username>/<dataset-name>`): fastest for solo contributions; ready immediately after sign-up.
   - **Lab / Team Organization** (`<lab-org>/<dataset-name>`): recommended for lab releases — free to create at `https://huggingface.co/organizations/new` so multiple lab members can co-maintain datasets under one lab name.

Ask the user for the final `<owner>/<dataset-name>` they want to use (suggest lowercase kebab-case matching `<slug>`, e.g. `my-lab/libero-rua-rollouts`), and record it as `hf_dataset_id` in `submission.json`.

---

## 3. Create an Access Token & Log In Safely

1. Ask the user to create a token at `https://huggingface.co/settings/tokens`:
   - Click **Create new token** -> choose **Write** (simplest) or **Fine-grained** with **Write access to contents/settings of repos** under their personal account (and lab org if publishing there).
2. **Security rule**: Never hardcode tokens into scripts, `submission.json`, or Git files, and never ask the user to commit `.env` or token files.
3. Have the user run login directly in their own terminal (or on a headless SSH server):
   ```bash
   hf auth login
   ```
   *(If their older CLI only has `huggingface-cli`, use `huggingface-cli login`. On headless machines where interactive paste is inconvenient, they can export `HF_TOKEN` in their own shell session.)*
4. Verify authentication and confirm which namespaces they can write to:
   ```bash
   hf auth whoami
   ```

---

## 4. Create the Dataset Repo & Upload Packed Files

Wait for the user's explicit confirmation of the exact target repo ID, visibility, and local folder before running create/upload commands.

1. **Create the dataset repository** (default public so ShareRUA CI can verify it):
   ```bash
   hf repo create <your-org-or-user>/<dataset-name> --repo-type dataset
   ```
   - If the user wants to inspect the repo privately first, add `--private` and remind them to switch it to **Public** under HF **Settings** before opening the final ShareRUA PR (unless submitting under a maintainer-approved private staging workflow).
2. **Upload only the clean packed folder** (never upload raw scratch files):
   - **Tier 1 (`Parquet Standard`, recommended)**:
     ```bash
     hf upload <your-org-or-user>/<dataset-name> workspace/<slug>/hf_dataset --repo-type dataset
     ```
   - **Tier 2 (`JSONL Compatible`)**:
     ```bash
     hf upload <your-org-or-user>/<dataset-name> workspace/<slug>/staging --repo-type dataset
     ```
   - **Very large datasets (>10 GB or unstable networks)**: recommend `hf upload-large-folder <your-org-or-user>/<dataset-name> workspace/<slug>/hf_dataset --repo-type dataset` (resumable, multi-commit).

---

## 5. Verify the Remote Repo & Pin `hf_revision`

After upload finishes:

1. Confirm the key files exist on Hugging Face (`README.md`, `contract.json`, `<dataset-name>.html`, and `data/*.parquet` for Tier 1 or `rollouts.jsonl` for Tier 2).
2. Fetch the 40-character commit SHA of `main` and write it into `contributions/<slug>/submission.json` (`hf_revision`):
   ```bash
   python3 -c "from huggingface_hub import HfApi; print(HfApi().dataset_info('<your-org-or-user>/<dataset-name>').sha)"
   ```
3. Re-run `python3 datakit/scripts/pack_submission.py workspace/<slug> ...` (or update `validation_report.json`'s `submission_json_sha256` if `hf_revision` changed) and run the remote preflight check:
   ```bash
   python3 portal/scripts/audit_pr.py contributions/<slug> --verify-hf --verify-content --markdown
   ```
4. Hand back to [`share-concierge` Step 5](../share-concierge/SKILL.md#step-5-package-preview-upload-pr) to review the final summary and open the lightweight ShareRUA PR.
