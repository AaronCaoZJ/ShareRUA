# ShareRUA 开源数据收录与 Hugging Face 收藏台账

> 核验时间：2026-12-22（基线：`main @ 20e3904` + 实时 HF API 权限核查）
> 用途：梳理已合入 `main` 的全部 34 个社区数据集的 **Public / Private 可见性分布**、**外部贡献者仓库清单（方便手动或批量加入 HF `shareRUA` 收藏夹）**，以及公开发布前的 `verified.json` 与剩余 5 个内部 PR 待办。

---

## 一、全局总览

| 分组 | 数据集数 | 轨迹数 (Episodes) | 监督轮次 (Turns) | 托管与可见性 | HF 收藏夹状态 |
| --- | ---: | ---: | ---: | --- | --- |
| **1. 外部贡献者 Public 数据集** | **7** | **33,203** | **1,965,789** | 贡献者自有 HF 命名空间 · `Public` | `[x]` 已全部加入私有 `Community Datasets` 收藏夹 |
| **2. `shareRUA/*` 已公开数据集** | **9** | **770** | **54,224** | `shareRUA` 组织名下 · `Public` | `[ ]` 可选加入收藏夹 |
| **3. `shareRUA/*` 内部暂存数据集** | **18** | **16,436** | **315,428** | `shareRUA` 组织名下 · `Private` | 公开发布前统一转 `Public` 后收录 |
| **合计（已合入 `main`）** | **34** | **50,409** | **2,335,441** | **16 Public + 18 Private** | `portal/registry/verified.json` 当前为 `0` |

### 现有 HF `shareRUA` 组织收藏夹（实时核查）

- **`Community Datasets`**（**暂时私有 `Private`**，仅 `shareRUA` 组织成员可见）：[`https://huggingface.co/collections/shareRUA/community-datasets-6b2a102ebf715b56163246de`](https://huggingface.co/collections/shareRUA/community-datasets-6b2a102ebf715b56163246de)
  - 已收入全部 **7 个外部贡献者 Public 数据集**（后续公开时一键改 Public，并可按需把组织名下数据集一并加入）。
- **`Opensource data`**（公开）：[`https://huggingface.co/collections/shareRUA/opensource-data-6b12c66d077cbc7e3ad5ba9a`](https://huggingface.co/collections/shareRUA/opensource-data-6b12c66d077cbc7e3ad5ba9a)
  - 当前已收（2 个参考开源源）：
    - [`Einsia/RoboUniverse-10K`](https://huggingface.co/datasets/Einsia/RoboUniverse-10K)
    - [`xlangai/RoboWild`](https://huggingface.co/datasets/xlangai/RoboWild)

---

## 二、外部贡献者 Public 数据集（7 个 · 优先加入 HF 收藏夹）

均托管在贡献者自己的 Hugging Face 账号/组织下、已通过 `audit_pr.py --verify-hf` 并合入 `main`：

| 已加收藏 | Slug | HF 数据集仓库（直达链接） | 贡献者 / 机构 | 场景 / Benchmark | 域 | 格式档位 | 轨迹数 | 监督轮次 | Split |
| :---: | --- | --- | --- | --- | --- | --- | ---: | ---: | --- |
| `[x]` | `openeta` | [`SII-ZhangYiFei/OpenETA-ShareRUA`](https://huggingface.co/datasets/SII-ZhangYiFei/OpenETA-ShareRUA) | OpenETA 团队 (OpenETA) | `custom_openeta` (7 基准) | Simulation | `Parquet Standard` (724 分片) | 20,700 | 564,698 | `eval` |
| `[x]` | `efe_trajectories` | [`MLL-Lab/efe-trajectories`](https://huggingface.co/datasets/MLL-Lab/efe-trajectories) | Embodied First Exam Team (MLL Lab) | `custom_embodied_first_exam` | Simulation | `Parquet Standard` | 12,129 | 1,394,360 | `eval` |
| `[x]` | `robodojo-failure-recovery-demos` | [`WANGAndyYucheng/robodojo-failure-recovery-demos`](https://huggingface.co/datasets/WANGAndyYucheng/robodojo-failure-recovery-demos) | Yucheng Wang (HKUST) | `robodojo` | Simulation | `Parquet Standard` | 250 | 3,719 | `train` |
| `[x]` | `robodojo-fluid-granular-manipulation-demos` | [`WANGAndyYucheng/robodojo-fluid-granular-manipulation-demos`](https://huggingface.co/datasets/WANGAndyYucheng/robodojo-fluid-granular-manipulation-demos) | Yucheng Wang (HKUST) | `custom_robodojo_fluid_media` | Simulation | `Parquet Standard` | 61 | 1,396 | `train` |
| `[x]` | `robodojo-fable5-code-agent-rollouts` | [`WANGAndyYucheng/robodojo-fable5-code-agent-rollouts`](https://huggingface.co/datasets/WANGAndyYucheng/robodojo-fable5-code-agent-rollouts) | Yucheng Wang (HKUST) | `robodojo` | Simulation | `Parquet Standard` | 40 | 1,238 | `train` |
| `[x]` | `robodojo-cross-embodiment-franka-demos` | [`WANGAndyYucheng/robodojo-cross-embodiment-franka-demos`](https://huggingface.co/datasets/WANGAndyYucheng/robodojo-cross-embodiment-franka-demos) | Yucheng Wang (HKUST) | `custom_robodojo_retarget_franka` | Simulation | `Parquet Standard` | 20 | 260 | `train` |
| `[x]` | `libero_h800_opus_code_demo` | [`dannyXSC/libero-h800-opus-code-demo`](https://huggingface.co/datasets/dannyXSC/libero-h800-opus-code-demo) | Sicheng Xie (StarVLA / MSRA) | `libero` | Simulation | `JSONL Compatible` | 3 | 118 | `train` |

### 纯 Repo ID 列表（方便一键复制批量添加）

```text
SII-ZhangYiFei/OpenETA-ShareRUA
MLL-Lab/efe-trajectories
WANGAndyYucheng/robodojo-failure-recovery-demos
WANGAndyYucheng/robodojo-fluid-granular-manipulation-demos
WANGAndyYucheng/robodojo-fable5-code-agent-rollouts
WANGAndyYucheng/robodojo-cross-embodiment-franka-demos
dannyXSC/libero-h800-opus-code-demo
```

---

## 三、`shareRUA/*` 组织下已 Public 的数据集（9 个 · 770 eps）

全部由 `Yuxin Chen`（`@yx-chen-ust`）贡献，目前在 HF 上已为 **Public** 状态（含 1 个真机 Franka GELLO 数据集）：

| 已加收藏 | Slug | HF 数据集仓库 | 场景 / Benchmark | 域 | 轨迹数 | 监督轮次 | Split |
| :---: | --- | --- | --- | --- | ---: | ---: | --- |
| `[ ]` | `yuxin-libero-chunks` | [`shareRUA/libero-training-conversations-gpt62-astra-high-225ep`](https://huggingface.co/datasets/shareRUA/libero-training-conversations-gpt62-astra-high-225ep) | `libero` | Simulation | 225 | 14,718 | `eval` |
| `[ ]` | `yuxin-robodojo-chunks` | [`shareRUA/robodojo-training-conversations-gpt61-terra-high-175ep`](https://huggingface.co/datasets/shareRUA/robodojo-training-conversations-gpt61-terra-high-175ep) | `robodojo` | Simulation | 175 | 22,822 | `eval` |
| `[ ]` | `yuxin-franka-gello` | [`shareRUA/franka-gello-single-dual-arm`](https://huggingface.co/datasets/shareRUA/franka-gello-single-dual-arm) | `custom_franka_gello` | **RealWorld** | 140 | 6,694 | `split_by_episode_meta` |
| `[ ]` | `yuxin-vla-arena-rollouts` | [`shareRUA/vla-arena-success-rollouts-terra-high`](https://huggingface.co/datasets/shareRUA/vla-arena-success-rollouts-terra-high) | `vla_arena` | Simulation | 119 | 4,113 | `eval` |
| `[ ]` | `yuxin-libero-rollouts` | [`shareRUA/libero-success-rollouts-terra-high`](https://huggingface.co/datasets/shareRUA/libero-success-rollouts-terra-high) | `libero` | Simulation | 69 | 2,842 | `eval` |
| `[ ]` | `yuxin-domino-rollouts` | [`shareRUA/domino-success-rollouts-terra-high`](https://huggingface.co/datasets/shareRUA/domino-success-rollouts-terra-high) | `domino` | Simulation | 20 | 2,105 | `eval` |
| `[ ]` | `yuxin-google-robot-rollouts` | [`shareRUA/simplerenv-google-robot-success-rollouts-terra-high`](https://huggingface.co/datasets/shareRUA/simplerenv-google-robot-success-rollouts-terra-high) | `simplerenv` | Simulation | 12 | 506 | `eval` |
| `[ ]` | `yuxin-widowx-rollouts` | [`shareRUA/simplerenv-widowx-success-rollouts-terra-high`](https://huggingface.co/datasets/shareRUA/simplerenv-widowx-success-rollouts-terra-high) | `simplerenv` | Simulation | 6 | 207 | `eval` |
| `[ ]` | `yuxin-robodojo-rollouts` | [`shareRUA/robodojo-success-rollouts-terra-high`](https://huggingface.co/datasets/shareRUA/robodojo-success-rollouts-terra-high) | `robodojo` | Simulation | 4 | 217 | `eval` |

---

## 四、`shareRUA/*` 组织下仍为 Private 的内部数据集（18 个 · 16,436 eps）

公开发布前需确认隐私与授权后统一切换为 `Public`（含 5 个真机数据集，共 `1,535` 条真机轨迹）：

| 待转公开 | Slug | HF 数据集仓库 | 贡献者 | 域 | 轨迹数 | 监督轮次 |
| :---: | --- | --- | --- | --- | ---: | ---: |
| `[ ]` | `rua-ecot` | [`shareRUA/libero-90originaldemos-cotfilling`](https://huggingface.co/datasets/shareRUA/libero-90originaldemos-cotfilling) | ShareRUA Maintainers | Simulation | 3,917 | 58,516 |
| `[ ]` | `rua-guava` | [`shareRUA/guava-4b-tabletop-sft`](https://huggingface.co/datasets/shareRUA/guava-4b-tabletop-sft) | ShareRUA Maintainers | Simulation | 2,268 | 18,095 |
| `[ ]` | `rua-deepthink` | [`shareRUA/libero-originaldemos-cotfilling`](https://huggingface.co/datasets/shareRUA/libero-originaldemos-cotfilling) | ShareRUA Maintainers | Simulation | 1,693 | 28,096 |
| `[ ]` | `rua-eb-habitat` | [`shareRUA/embodiedbench-habitat-rollout`](https://huggingface.co/datasets/shareRUA/embodiedbench-habitat-rollout) | ShareRUA Maintainers | Simulation | 1,651 | 5,302 |
| `[ ]` | `rua-eb-alfred` | [`shareRUA/embodiedbench-alfred-rollout`](https://huggingface.co/datasets/shareRUA/embodiedbench-alfred-rollout) | ShareRUA Maintainers | Simulation | 1,567 | 2,836 |
| `[ ]` | `rua-eb-nav` | [`shareRUA/embodiedbench-nav-rollout`](https://huggingface.co/datasets/shareRUA/embodiedbench-nav-rollout) | ShareRUA Maintainers | Simulation | 1,214 | 5,077 |
| `[ ]` | `rua-pear` | [`shareRUA/libero-pear27b-rollout`](https://huggingface.co/datasets/shareRUA/libero-pear27b-rollout) | ShareRUA Maintainers | Simulation | 940 | 12,760 |
| `[ ]` | `libero_claude_code_agent` | [`shareRUA/libero-claude-code-agent`](https://huggingface.co/datasets/shareRUA/libero-claude-code-agent) | Sicheng Xie | Simulation | 719 | 43,210 |
| `[ ]` | `real_piper_codex_agent` | [`shareRUA/real-piper-codex-agent`](https://huggingface.co/datasets/shareRUA/real-piper-codex-agent) | Sicheng Xie | **RealWorld** | 540 | 36,081 |
| `[ ]` | `real_piper_codex_agent_partial` | [`shareRUA/real-piper-codex-agent-partial`](https://huggingface.co/datasets/shareRUA/real-piper-codex-agent-partial) | Sicheng Xie | **RealWorld** | 510 | 46,759 |
| `[ ]` | `rua-eb-man` | [`shareRUA/embodiedbench-man-rollout`](https://huggingface.co/datasets/shareRUA/embodiedbench-man-rollout) | ShareRUA Maintainers | Simulation | 365 | 585 |
| `[ ]` | `b3-teleop-cotfilling` | [`shareRUA/b3-teleop-cotfilling`](https://huggingface.co/datasets/shareRUA/b3-teleop-cotfilling) | ShareRUA Maintainers | **RealWorld** | 306 | 8,837 |
| `[ ]` | `robotwin-gpt6-cotfilling` | [`shareRUA/robotwin-gpt6-cotfilling`](https://huggingface.co/datasets/shareRUA/robotwin-gpt6-cotfilling) | ShareRUA Maintainers | Simulation | 250 | 1,710 |
| `[ ]` | `robocasa365-gpt6-cotfilling` | [`shareRUA/robocasa365-gpt6-cotfilling`](https://huggingface.co/datasets/shareRUA/robocasa365-gpt6-cotfilling) | ShareRUA Maintainers | Simulation | 176 | 25,344 |
| `[ ]` | `rua-starroboharness` | [`shareRUA/robodojo-starroboharness-codemoderollout-cotfilling`](https://huggingface.co/datasets/shareRUA/robodojo-starroboharness-codemoderollout-cotfilling) | ShareRUA Maintainers | Simulation | 128 | 11,956 |
| `[ ]` | `rua-yam` | [`shareRUA/yam-agentaspolicy-rollout`](https://huggingface.co/datasets/shareRUA/yam-agentaspolicy-rollout) | ShareRUA Maintainers | **RealWorld** | 102 | 5,285 |
| `[ ]` | `rua-datumwell` | [`shareRUA/droid-teleopdemos-cotfilling`](https://huggingface.co/datasets/shareRUA/droid-teleopdemos-cotfilling) | ShareRUA Maintainers | **RealWorld** | 77 | 3,101 |
| `[ ]` | `rua-astra-direct` | [`shareRUA/robodojo-gpt6astra-directrollout-cotfilling`](https://huggingface.co/datasets/shareRUA/robodojo-gpt6astra-directrollout-cotfilling) | ShareRUA Maintainers | Simulation | 13 | 1,878 |

---

## 五、尚未合入的 5 个内部待整改 PR（均由 `@SMARK2022` 提交）

外部贡献者 PR 已全部清零，目前仅剩以下 5 个内部 PR（均已在对应 PR 页留言具体整改要求）：

- `#8` `rua-robodojo-sft`（3,500 eps）：26.7 万张散图 `frames/` 撞 HF 100k API 列举上限，待转 `Parquet Standard` 分片。
- `#11` `rua-captain-libero`（1,448 eps）& `#12` `rua-captain-long`（588 eps）：含宿主机路径与 Codex 原始系统提示词泄露，待脱敏重传。
- `#43` [Draft] 仿真 VLA 合集（2,987 eps）& `#44` [Draft] 真机 VLA 合集（9,494 eps）：`holdout_verified: false`、自定义多源预览 HTML 不匹配解析正则（`#44` 另缺 `outcome_tier` / 空 `fields`），待整改后转 Ready。

---

## 六、对外发布前联动清单

- [x] 将上述 **7 个外部 Public 数据集**加入 HF `shareRUA` 私有收藏夹 [`Community Datasets`](https://huggingface.co/collections/shareRUA/community-datasets-6b2a102ebf715b56163246de)；
- [ ] 对外发布时将该收藏夹切换为 `Public`（并按需补充组织名下数据集）；
- [ ] 将 18 个 `shareRUA/*` Private 数据集复核后批量切换为 `Public`；
- [ ] 批量更新 `portal/registry/verified.json`（填入 `in_sharerua_collection: true`、`collection_url`、`verified_at`），使官网卡片亮起官方认证徽章；
- [ ] 私有成员预览 Space [`shareRUA/portal-preview`](https://huggingface.co/spaces/shareRUA/portal-preview) 仅作内测使用，正式上线时开启 GitHub Pages（`rua-index/rua-index.github.io` + `rua-index/ShareRUA`）。
