# ShareRUA PR 问题追踪与整改方案

> **建立日期**：2026-12-21（基线 `rua-index/main` @ `a5c09e3`）  
> **用途**：集中记录当前全部 Open PR 与 CI / 门户流程中暴露出的系统性问题及单 PR 缺陷，按优先级逐项讨论定案后再落地修改。

---

## 一、全局快照（2026-12-21）

- **PR 总数**：44 个（13 Merged / 1 Closed / **30 Open**，去重 `#18` 后为 **29 个待合数据集**）
- **当前 CI 状态**：
  - `main` 分支最新提交 `a5c09e3`（PR #45 合入）：**FAILURE**（GitHub Pages 自动部署被阻断）
  - Open PR 中 **24 个绿灯**（`#8, #10–#12, #14–#16, #18, #22, #24–#37, #42`）、**6 个红灯**（`#38–#41, #43–#44`）

---

## 二、问题总清单（按逐项整改顺序）

| 编号 | 类别 | 涉及范围 | 现象与根因 | 状态 |
| --- | --- | --- | --- | --- |
| **P1** | 架构 / CI 机制 | `main` 部署（`a5c09e3`）、`efe_trajectories`（#23）、连坐 PR `#38–#41` | 已合并数据集的作者后续在 HF 推送了正常更新（MLL Lab 删掉 8 条仿真发散轨迹，改写 6 个分片 SHA256）；PR #45 虽已隔离单数据 PR，但 `push` 到 `main` 发布 Pages 仍执行全库远端 SHA256 强校验，导致 `main` 部署红灯且后续任何作者更新 HF 都会再次击穿主站 | ✅ **已合入 `main`（`28ec400`）** |
| **P2** | 校验脚本 / PR 质量 | `#43`（`rua-sim-vla-demos-sft`）、`#44`（`rua-real-vla-demos-sft`） | 两个合并多源 Draft PR 各自存在 2 个硬性 `ERROR`：① `submission.json` 中 `holdout_verified: false`；② 自定义多源预览 HTML 使用 `const SOURCES = {...}; const PAYLOAD = SOURCES[sourceKey];`，不匹配 `audit_pr.py` 仅认字面量 `const PAYLOAD = {...};` 的正则；另 `#44` 缺 `outcome_tier`、`contract.json` 的 `state_spec/action_spec.fields` 为空 | ⬜ 待处理 |
| **P3** | 门户统计 / 命名规范 | `#42`（`custom_franka_gello`）、`#44`（`custom_real_vla_demos`）、`#32/#35`（`real_franka` 填报 Piper） | 门户与榜单当前用 `benchmark_id.startswith("real_")` 判定真机，`custom_*` 命名的真机数据集（`#42` 140 ep、`#44` 9,494 ep）会被计为 0 条真机；同时 `#32/#35` 为 AgileX Piper 真机但填了 `real_franka` | ⬜ 待处理 |
| **P4** | 外部 Public PR 合入 | `#37`（`openeta`）、`#38–#41`（`@WANGAndyYucheng` RoboDojo 4 套） | 5 个均为高质量 Public 仓：`#37` 已于 12-19 合并 `main` 转绿（Custom + Adapter）；`#38–#41` 本地单审全部 `PASS (E=0, W=0)`，仅需重跑/同步 `main` 即可合入 | ⬜ 待处理 |
| **P5** | 新一轮内部 PR 抽检 | `#22`, `#24–#36`, `#42`（15 个 CI 绿灯 PR） | 均托管在 Private `shareRUA/*`，尚未完成逐批真实帧 / EEF 状态 / 防泄露抽检；已知小问题：`#22`/`#31` 预览 HTML 体积大（38.9 MB / 17.0 MB）、`#31`/`#33` 缺 EEF `state_spec`、`#32`/`#35` 有 18/13 个 layout 超配额、`#42` 单/双臂相机数混排告警 | ⬜ 待处理 |
| **P6** | 历史 PR 遗留缺陷与清理 | `#8`, `#10–#12`, `#14–#16`, `#18`（8 个早期 PR） | `#18` 与已合并 `#9` 100% 重复可直接关闭；`#8` 26.7 万散图撞 HF 100k API 上限需重打包 Parquet；`#11/#12` 含宿主机绝对路径与 Codex 系统提示词需脱敏；`#10/#14/#15/#16` 为轻微告警（重复打印 `Available tools:` / 略超 10/layout）待拍板 | ⬜ 待处理 |
| **P7** | 上线前公共配置 | 全站 `shareRUA/*` Private 仓、Benchmark 注册表、Pages 体积 | 外部公开前需批量切换 Private HF 仓为 Public 并登记 `verified.json`；评估是否注册 `embodiedbench`/`guava`/`real_piper` 等新场景；按需启用 HF Static Space 预览解耦 | ⬜ 后续阶段 |

---

## 三、P1 专题：外部 HF 仓库「合入后正常更新 / 分片漂移」机制设计

### 1. 真实场景与核心矛盾
- ShareRUA 采用**联邦托管模式**：数据本体留在贡献者自己的 Hugging Face 仓库（如 `MLL-Lab/efe-trajectories`、`SII-ZhangYiFei/OpenETA-ShareRUA`）。
- 合入 ShareRUA 后，原作者**必然会持续维护与更新**其 HF 仓库（例如删掉仿真发散轨迹、修正标注、补全任务、更新 README）。
- 当前机制把 **「PR 入库瞬间的防篡改校验」** 与 **「主站全库历史发布」** 绑在了一起，且校验目标写死为移动分支 `tree/main`，导致：
  - 任意一个外部作者在 HF 改 1 个分片，整个 ShareRUA 的 `main` CI 与 GitHub Pages 自动部署就会立刻崩溃。

### 2. 推荐的三层解耦设计（待确认）

1. **版本锁定层（`hf_revision` 提交锚定）**
   - 在 `submission.json` 新增可选（推荐）字段 `hf_revision`（Hugging Face 仓库 40 位 Git Commit SHA，旧数据未填时默认回退 `main`）。
   - `audit_pr.py --verify-hf` 优先按 `tree/<hf_revision>` 校验 Parquet 分片与预览 HTML，确保**已审计版本永久可复现**；同时可额外比对 `main` HEAD，若远端有新提交仅输出非阻断的 `upstream_updated` 提示。
   - 配套让 `pack_submission.py` / 贡献者提交流程自动记录或提示填入上传后的 `hf_revision`。
2. **CI 职责拆分层（入库强闸门 vs 发布稳定性 vs 定时巡检）**
   - **`pull_request`（单数据 PR）**：保持强闸门，仅对本次 PR 变更的 `contributions/<slug>/` 执行严格 `--verify-hf`（按 `hf_revision` 或 `main`）。
   - **`push` 到 `main`（构建与部署 Pages）**：只跑本地确定性校验（单测、JSON/契约规范、站点构建 + 容错拉取预览），**不再因某个历史外部 HF 仓漂移而打断主站部署**。
   - **独立定时巡检 Workflow（`schedule` / `workflow_dispatch`，如每日或每周）**：对全库 `contributions/*` 跑 `--verify-hf`，生成健康报告并区分 `SYNCED` / `UPSTREAM_UPDATED`（远端有更新）/ `BROKEN`（仓库不可达或删除），不阻断主站。
3. **作者更新通道层（轻量同步机制）**
   - 作者在 HF 做了小范围清洗或增量更新（如 `efe_trajectories` 删 8 条坏轨迹）时，提供一键同步脚本/命令（如更新 `hf_revision` + 分片 SHA256 + 统计摘要）发一个轻量同步 PR 即可刷新登记状态，不必重走全流程或新建 slug；破坏性大改仍沿用 `supersedes` 替换机制。

### 3. 已确认定案与落地清单（2026-12-21）
- [x] 引入可选（推荐但不强制）的 `hf_revision` 字段（40 位小写 HF commit SHA 或 `main`），向下兼容全部旧 PR 与存量贡献（`submission.schema.json`、`validate.py`、`audit_pr.py`、`build_site.py`）；锁定后校验看 `tree/<hf_revision>`，远端 `main` 有新提交仅出非阻断 `upstream_updated` 提示。
- [x] 拆分 `main` 部署与远端巡检：`.github/workflows/ci_and_pages.yml` 在 `pull_request` 仅对 PR 变更的 `contributions/<slug>/` 执行 `--verify-hf` 强校验，在 `push` 到 `main` 发布 Pages 时只跑全库本地确定性校验，不再被历史外部 HF 漂移卡死。
- [x] 新增手动触发远端巡检与轻量同步能力：`.github/workflows/hf_health_patrol.yml`（`workflow_dispatch`）、`portal/scripts/hf_health_patrol.py`（巡检五态分类 + `--sync <slug>` 一键同步）及维护者技能 `datakit/skills/maintainer-hf-patrol/SKILL.md`（已登记进 `AGENTS.md`）。
- [x] 已将 `contributions/efe_trajectories` 同步到 MLL Lab 最新版 `fbe269ae7b57c6571e7abc63eee9edfea37286f9`（已删除 8 条发散轨迹、刷新 6 个分片 SHA256，`audit_pr.py --verify-hf` 全过）。
- [x] 同步升级排名计算至 `sharerua.ranking.v2`（零贡献者额外负担）：① 个人/机构榜按 `(benchmark_id × 类别)` 聚合后再开根号 `sqrt(episodes)`，原地更新 1 个大 slug 与拆成多个小 PR 得分完全一致，跨场景多样性仍独立叠加；② `--sync` 自动保留原 `submitted_at`、记录 `updated_at` 并锁定 `initial_episodes`，原地扩容不再事后挤占后来者的 Scene Pioneer（前 1,000 条 1.5x）名额。
