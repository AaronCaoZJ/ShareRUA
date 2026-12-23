# Credit, Incentives, and Ranking (`sharerua.ranking.v3`)

ShareRUA is built as a shared community commons for Robot-Use Agent (RUA) trajectories. This document explains how contributor credit, the Contributors Wall ordering, and **ShareRUA Technical Report** co-authorship work.

> **Living and always transparent**: As ShareRUA grows across new embodiments, simulators, and real-robot platforms, the community and maintainers will continue refining this calculation over time via open Pull Requests and Discussions. Every revision is versioned, documented here, and implemented identically in [`portal/scripts/build_site.py`](../../portal/scripts/build_site.py) with regression tests in [`portal/tests/test_datakit.py`](../../portal/tests/test_datakit.py): no hidden weights or black-box rankings.

---

## 1. Core Principles

1. **Full ownership stays with contributors**: Datasets live under your own Hugging Face user or organization so downloads, stars, and citations remain yours.
2. **Value-oriented ordering, objective metrics on display**: The Contributors Wall displays objective metrics (`Datasets`, `Episodes`, `Turns`, `Layouts`, and contribution highlights) and lets visitors sort by multiple views (`Overall`, `Turns`, `Layouts`, `Episodes`) as well as switch between **Individuals** and **Organizations / Labs**. The default ordering uses the transparent contribution score below rather than raw episode counts alone.
3. **Rewarding scarcity, diversity, and cold-start pioneering**: Real-robot recordings, original closed-loop agent rollouts, rich layout diversity, multi-turn reasoning depth, complete standardization, and opening up new scenes all receive explicit recognition.
4. **Lasting credit across quality iterations**: If a later community contribution supersedes an earlier dataset (`replacement_dataset`), the original contributor permanently keeps their Hugging Face repository, historical record on the Contributors Wall, and Technical Report co-authorship. Active volume totals and active ordering count only the currently active version so trajectories are not counted twice.

---

## 2. Active Contribution Formula (`sharerua.ranking.v3`)

Every active, validated community dataset (`validation_status == "PASS"`, non-example, non-superseded) receives a transparent `dataset_score` computed purely from fields already present in `submission.json` and `validation_report.json`:

```text
dataset_score = base_scale * origin_multiplier * quality_multiplier * pioneer_multiplier
```

### 2.1 Scale, Multi-Turn Decision Volume, and Layout Diversity (`base_scale`)

- **Full standardized datasets (`Parquet Standard` and `JSONL Compatible`)**:
  - Balances **episode breadth** and **multi-turn supervised decision volume** 50/50 (treating `20` supervised turns as one standard multi-turn episode unit, with average turns per episode capped at `120` to prevent high-frequency raw-control inflation):
    `scale = 10 * (0.5 * sqrt(episodes) + 0.5 * sqrt(episodes * min(avg_turns, 120) / 20))`
  - **Honest layout diversity**: Unannotated layouts (`unique_layouts == 0`) receive a neutral `1.0x` (never rewarded above real annotations). Annotated layouts (`unique_layouts > 0`) earn up to `+25%` combining both absolute distinct layouts (up to 1,000) and layout-to-episode ratio:
    `diversity_factor = 1.0 + 0.15 * min(1.0, log1p(unique_layouts) / log1p(1000)) + 0.10 * sqrt(min(unique_layouts, episodes) / episodes)`
  - `base_scale = scale * diversity_factor`
- **Zero-reupload lightweight index (`Custom + Adapter`)**:
  - Indexed with a sample-verified preview and reproducible `converter.py`, receiving a lightweight community-index base (`8 + 2 * sqrt(min(verified_sample_episodes, 25))`). Upgrading the dataset to full `Parquet Standard` or `JSONL Compatible` automatically updates it to full scale credit.

### 2.2 Scene & Collection Effort (`origin_multiplier`)

| Collection Category | Multiplier | Notes |
| --- | ---: | --- |
| Real-robot original (`RealWorld` / `real_*`, `success_complete` or standard) | `2.5x` | Reflects physical hardware, setup, and collection effort |
| Real-robot `goal_directed_partial` | `1.5x` | Values meaningful partial progress while prioritizing full completions |
| Original closed-loop simulation (`native_agentic`, `evaluation_rollout`, `rl_rollout`) | `1.5x` | Online policy/agent interaction with real execution feedback |
| Original simulation demonstrations (`teleop_demo`, `scripted_demo`) | `1.0x` | Baseline original simulation trajectories |
| Public dataset standardization (`public_dataset_conversion`) | `0.7x` | Recognizes curation, contract alignment, and re-packaging work |
| Keyframe rationale augmentation (`keyframe_rationale_augmentation`) | `0.6x` | Adds grounded `<think>` reasoning to existing trajectories |
| Quality replacement bonus (`replacement_dataset`) | `x 1.15` | Applied on top of the dataset's category multiplier for verified defect fixes |

### 2.3 Reasoning & Format Standardization (`quality_multiplier`)

`quality_multiplier = cot_factor * format_factor`

| Dimension | Setting | Factor |
| --- | --- | ---: |
| Reasoning (`cot_source`) | `native` (decision-time reasoning) | `1.2x` |
| Reasoning (`cot_source`) | `retrospective_synthetic` (keyframe / retrospective CoT) | `1.1x` |
| Reasoning (`cot_source`) | `none` (direct actions) | `1.0x` |
| Storage format | `Parquet Standard` (`data/*.parquet`) | `1.0x` |
| Storage format | `JSONL Compatible` (`rollouts.jsonl + frames/`) | `0.95x` |
| Storage format | `Custom + Adapter` | `1.0x` (paired with lightweight index `base_scale`) |

### 2.4 Scene Cold-Start Pioneer Bonus (`pioneer_multiplier`)

Opening up a new scene or benchmark takes extra effort. For every unique scene (`benchmark_id` in the registry or an approved new `custom_<name>` scene), the **first 1,000 active full-standard episodes** (ordered chronologically by `submitted_at`, then `slug`) receive a **`1.5x` Scene Pioneer weight**:

```text
pioneer_eps        = max(0, min(1000 - existing_active_scene_episodes, dataset_episodes))
pioneer_multiplier = 1.0 + 0.5 * (pioneer_eps / dataset_episodes)
```

If a submission crosses the 1,000-episode boundary on a scene, the episodes inside the first 1,000 receive `1.5x` and the remainder receive `1.0x` smoothly with no cliff. Contributors with `pioneer_eps > 0` receive a **Scene Pioneer** highlight on the Contributors Wall.

### 2.5 Multi-Author Credit, Organization View, and In-Place Updates

- **Individual detail view**: Always lists every dataset a contributor participated in along with each dataset's full scale.
- **Update-fair aggregation (no penalty for updating in place)**: On the Contributors Wall and Organizations Wall, a contributor's (or lab's) active full-standard datasets within the same `benchmark_id` are aggregated **before** applying `sqrt(episodes)`, with episode-weighted `origin_multiplier` and `quality_multiplier`. Updating one slug from 200 to 1,000 episodes—or splitting complete and partial runs on the same robot into separate PRs—never inflates scores, while contributing across distinct benchmarks still adds independently to reward multi-scene diversity. For a single dataset with `N` co-authors (or `K` collaborating affiliations), this reduces identically to `dataset_score / sqrt(N)` (or `/ sqrt(K)`).
- **Dual-affiliated contributors (`A / B`)**: When a contributor belongs to two organizations (e.g., `"StarVLA / MSRA"` or `"ZJU / HKU"`), `build_site.py` splits on `/` (normalizing `"StarVLA"` to `"StarVLA Community"`) so the dataset is credited to **both** organizations on the Organizations Wall, with each side receiving **`0.8x`** contribution score weight (`divisor = 1 / 0.8^2 = 1.5625`).
- **In-place HF updates without retroactive pioneer crowd-out**: When an existing slug is synced in place (`hf_revision` + `updated_at`), its original `submitted_at` is kept and its claim on the 1,000-episode Scene Pioneer window is automatically capped at its initial episode count (`initial_episodes` or maintainer-set `pioneer_episodes_cap` in `verified.json`). Authors get full scale credit for newly added episodes without taking Scene Pioneer bonuses away from later contributors.

---

## 3. ShareRUA Technical Report Co-Authorship

Contributors of merged reusable trajectory datasets co-author the **ShareRUA Technical Report**. Contributor listings and report ordering reflect real data value (originality and real-robot effort, scene and layout diversity, multi-turn reasoning depth, and ready-to-use packaging such as `Parquet Standard` or `JSONL Compatible`).

- Contributors are tracked transparently via `contributions/<slug>/submission.json -> contributors`.
- Fully standardized datasets (`Parquet Standard` or `JSONL Compatible`) naturally carry stronger ready-to-use weight than sample-indexed `Custom + Adapter` listings, and upgrading a `Custom + Adapter` repo to full Parquet/JSONL updates its credit automatically. Exact authorship conventions across formats and ordering are kept transparent and refined together with the community rather than locked into rigid gatekeeping rules.
- Even when a later quality upgrade supersedes an earlier version, the original contributors permanently keep their Hugging Face repository, historical record on the Contributors Wall, and Technical Report co-authorship.

---

## 4. Evolving This Policy

Have suggestions for improving weights, new robotics modalities, or verification credit? Open a discussion in [`rua-index/ShareRUA` Discussions](https://github.com/rua-index/ShareRUA/discussions) or a Pull Request updating this document alongside [`portal/scripts/build_site.py`](../../portal/scripts/build_site.py). Any change updates the formula version (e.g. `sharerua.ranking.v3`) and applies transparently across all datasets.
