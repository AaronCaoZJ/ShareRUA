# ShareRUA 数据集 PR 核查与状态台账

> **最后更新**：2026-12-14（基线 `main` @ `4f5f9ce`）  
> **维护目的**：持续追踪全部社区数据 PR 的合并状态、Hugging Face 仓库实测抽检情况、已知小瑕疵与待修复阻断项，便于维护者统一推进数据上线、公开切换与认证登记。

---

## 总览快照

| 维度 | 当前 `main` 已合并 | 仍 Open 待处置（去重 `#18`） | 全部合并预期 |
| --- | --- | --- | --- |
| 社区数据集数 | **9**（另含 1 个参考示例） | **7**（+1 重复 Draft `#18`） | **16** |
| 总轨迹数（Episodes） | **7,238** | **12,236** | **19,474** |
| 总监督轮次（Supervised Turns） | **122,126** | **130,863** | **252,989** |
| Hugging Face 公开状态 | 1 Public（`#2`） / 8 Private | 7 Private | 公开上线前需将 15 个 `shareRUA/*` 仓库切为 Public |

---

## 一、已合并数据集台账（9 个数据集 · 7,238 ep · 122,126 turns）

> 全部 9 个 PR 均已通过 CI 校验与 HF 真实样本/图像抽查（`E=0`，无坏图/黑图），已合入 `rua-index/ShareRUA` `main`。

| PR | Merge Commit | Slug | 场景 / Split | 格式 / HF 大小 | 规模 (Ep / Turns) | Hugging Face 仓库 | 抽检发现与备注 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| **#2** | `3866759` | `libero_h800_opus_code_demo` | `libero` / `train` | JSONL (<5 MB) | 3 / 118 | `dannyXSC/libero-h800-opus-code-demo` (**Public**) | 唯一外部个人署名（`Sicheng Xie @dannyXSC`）；640×640 图像正常；含 `converter.py`；路径已脱敏 `/workspace`；首轮含 `ls -la` |
| **#3** | `25e3936` | `rua-pear` | `libero` / `eval` | Parquet 5sh (1.00 GB) | 940 / 12,760 | `shareRUA/libero-pear27b-rollout` (Private) | v2 抽检 `E=0, W=0`；512×512 双视角正常；含 EEF 状态（`arm.x/y/z/rpy + gripper`）；有 `preview_image` 列 |
| **#4** | `7e47035` | `rua-astra-direct` | `robodojo` / `eval` | Parquet 1sh (0.22 GB) | 13 / 1,878 | `shareRUA/robodojo-gpt6astra-directrollout-cotfilling` (Private) | v2 抽检 `E=0, W=1`（长程 >50 轮提示）；480×360 三视角正常；含双臂 EEF 状态；有 `preview_image` 列 |
| **#5** | `9e056d8` | `rua-deepthink` | `libero` / `split_by_episode_meta` | Parquet 5sh (0.72 GB) | 1,693 / 28,096 | `shareRUA/libero-originaldemos-cotfilling` (Private) | v2 抽检 `E=0, W=0`；256×256 正常；含 EEF 状态；有 `preview_image` 列；小注：DeepThinkVLA 原始标注在 Turn 2 偶尔仍以 `"This is the initial frame."` 开头 |
| **#6** | `94f0f21` | `rua-ecot` | `libero` / `train` | Parquet 7sh (1.37 GB) | 3,917 / 58,516 | `shareRUA/libero-90originaldemos-cotfilling` (Private) | v2 抽检 `E=0, W=0`；224×224 正常；含 EEF 状态；结构化 JSON CoT 干净；有 `preview_image` 列 |
| **#7** | `a6b8271` | `rua-datumwell` | `real_franka` / `split_by_episode_meta` | Parquet 2sh (0.21 GB) | 77 / 3,101 | `shareRUA/droid-teleopdemos-cotfilling` (Private) | 真机 DROID；320×180 三视角正常；含 EEF 位姿与夹爪闭合度；有 `preview_image` 列；仅缺 `meta.layout_id` 告警 |
| **#9** | `5ffcd86` | `rua-starroboharness` | `robodojo` / `eval` | Parquet 10sh (2.29 GB) | 128 / 11,956 | `shareRUA/robodojo-starroboharness-codemoderollout-cotfilling` (Private) | v2 抽检 `E=0, W=1`（长程 >50 轮提示）；640×480 三视角正常；含双臂 EEF 状态；小注：当前唯一尚未带 `preview_image` 列的 Parquet 分片，不影响校验 |
| **#13** | `2ee9106` | `rua-yam` | `real_bimanual` / `train` | Parquet 51sh (9.50 GB) | 102 / 5,285 | `shareRUA/yam-agentaspolicy-rollout` (Private) | 真机双臂叠毛巾等任务；1920×1080 清晰；含 EEF+关节状态；小注：原图 1080p 导致 102 条占 9.50 GB（51 分片）、首轮带 9 张 `goal/` 示范图，后续可考虑按需降采样 |
| **#17** | `4f5f9ce` | `rua-eb-man` | `custom_eb_man` / `eval` | Parquet 1sh (0.19 GB) | 365 / 585 | `shareRUA/embodiedbench-man-rollout` (Private) | v2 抽检 `E=0, W=0`；500×500 图像带 3D 坐标轴与物体检测框；未超 layout 上限；使用未注册的 `custom_eb_man` |

---

## 二、待处置 Open PR 台账（8 个 PR）

### 1. 基本干净、带轻微告警（确认可接受即可合并，4 个 PR）

| PR | Slug | 规模 / HF 大小 | 场景 / Split | Hugging Face 仓库 | 抽检发现 |
| --- | --- | --- | --- | --- | --- |
| **#10** | `rua-guava` | 2,268 ep / 18,095 turns / 4.02 GB (16sh) | `custom_guava` / `train` | `shareRUA/guava-4b-tabletop-sft` (Private) | 数据质量好（512×512 图像干净，含失败抓取自纠错与 EEF 位姿），但首轮 prompt 里 `Available tools:` 重复打印了两遍、缺 `meta.layout_id`、使用未注册的 `custom_guava`；工具返回按 v1 拍平在 `user` |
| **#14** | `rua-eb-habitat` | 1,651 ep / 5,302 turns / 0.69 GB (4sh) | `custom_eb_habitat` / `eval` | `shareRUA/embodiedbench-habitat-rollout` (Private) | 500×500 图像与 JSON 规划干净（v2 抽检 `E=0`），但 **39 个 layout 为 11 条**（略超 `<=10/layout` 上限）；无 `system` 消息；使用未注册的 `custom_eb_habitat` |
| **#15** | `rua-eb-alfred` | 1,567 ep / 2,836 turns / 0.52 GB (3sh) | `custom_eb_alfred` / `eval` | `shareRUA/embodiedbench-alfred-rollout` (Private) | 同上，**29 个 layout 为 11 条**（略超上限）；使用未注册的 `custom_eb_alfred` |
| **#16** | `rua-eb-nav` | 1,214 ep / 5,077 turns / 1.22 GB (5sh) | `custom_eb_nav` / `eval` | `shareRUA/embodiedbench-nav-rollout` (Private) | 同上，**1 个 layout 为 11 条**（略超上限）；使用未注册的 `custom_eb_nav` |

### 2. 存在阻断项 / 需先修复再合（3 个 PR）

| PR | Slug | 规模 / HF 大小 | 场景 / Split | CI 状态 | 阻断项与建议动作 |
| --- | --- | --- | --- | --- | --- |
| **#8** | `rua-robodojo-sft` | 3,500 ep / 89,056 turns / 4.85 GB (JSONL) | `robodojo` / `eval` | **FAIL** | 仍为旧版散图 `frames/`（26.7 万张小图），**直接撞上 Hugging Face Hub API 的 100,000 文件列举截断上限**；且上次 CI 跑在配置私有 HF token 之前。流式直读确认 `rollouts.jsonl`（159.9 MB）与 `.html`（3.1 MB）本身干净且含双臂 EEF 状态 → **建议先重打包成 Parquet 分片并重跑 CI** |
| **#11** | `rua-captain-libero` | 1,448 ep / 7,716 turns / 2.98 GB (13sh) | `libero` / `train` | PASS | 512×512 图像正常，但抽检检出 **7 处宿主机路径泄漏**（`/data/captain/episodes/.../workspace`, `.git`, `.agents`, `.codex`）以及原始 `You are Codex, an agent based on GPT-6` 系统提示词；工具回执按 v1 拍平在 `user` → **建议先脱敏路径并清理系统提示词**（可选顺便升级 v2 `tools` + `role: "tool"`） |
| **#12** | `rua-captain-long` | 588 ep / 2,612 turns / 1.09 GB (5sh) | `libero` / `eval` | PASS | 与 `#11` 同源，抽检检出 **6 处宿主机路径泄漏** + 原始 Codex 系统提示词（与 `#11` 共享 lane 但为 `eval` 隔离） → **建议与 `#11` 一并脱敏后合并** |

### 3. 重复 / 待关闭 PR（1 个 PR）

| PR | Slug | 状态 | 说明 |
| --- | --- | --- | --- |
| **#18** *(Draft)* | `rua-starroboharness` | Open (Draft) | 经 `diff -ru` 确认与已合并的 **#9 字节 100% 完全一致**，现在可直接关闭 |

---

## 三、跨数据集共性待办（上线前核对清单）

1. **HF 仓库公开化 & 官方 Collection 认证**：
   - `#3`–`#17` 对应的 15 个 `shareRUA/*` 仓库目前均为 **Private**；对外正式开放站点前需批量切为 Public（否则外部访客无法直接加载卡片上的 HF 离线预览 HTML）。
   - 加入 Hugging Face `shareRUA` 官方 Collection 后，在 [verified.json](../portal/registry/verified.json) 登记认证条目。
2. **Benchmark 注册表补齐**：
   - `custom_guava`、`custom_eb_habitat`、`custom_eb_alfred`、`custom_eb_nav`、`custom_eb_man` 共 5 个数据集（7,065 条轨迹）尚未在 `portal/registry/benchmarks/` 注册，目前在门户统计中落入 `Custom`。需决策是否正式新增 `embodiedbench` 与 `guava` 场景配置。
3. **门户卡片展示细节优化**：
   - 工具/离散动作类数据集（`claude_code_tool_calls`、`python_tool_calls`、`tool_call`、`discrete_action_plan`）卡片当前仍显示 `1 DoF`，待将前端展示对齐为 `code/tool` / `discrete`。
   - `embodiment` 命名风格归一化（当前 `Franka Panda`、`Franka Panda in LIBERO`、`franka_panda`、`franka_panda_single_arm` 被拆成 4 个桶）。
4. **贡献者署名确认**：
   - `#3`–`#17` 目前统一署名为 `ShareRUA Maintainers (@rua-index)`，如需体现具体整理者个人署名可在公开前按需核对。
5. **原生工具调用范式升级（可选）**：
   - `#10 rua-guava`、`#11`/`#12 rua-captain-*` 目前按 v1 格式将工具返回拍平为 `role: "user"`；后续可在需要原生工具链训练时升级为 ShareRUA v2 超集（`tools` + `assistant.tool_calls` + `role: "tool"`）。

---

## 四、后续架构升级预案：Hugging Face Static Space 预览解耦（暂缓开启）

> **当前决定（2026-12-14）**：暂保持现有 GitHub Pages 同源构建方案（当前 `portal/site/reviews/` 仅 ~30 MB，远低于 Pages 1 GB 上限，且适配当前 Private 仓库内部预演）；待**对外公开上线**或**数据集规模接近 100–200+ 个**时再开启本方案。

### 为什么后续要切？
- Hugging Face Dataset 仓库的 `/resolve/main/*.html` 强制下发 `Content-Disposition: attachment`（只能下载，无法站内 `iframe` 渲染）；
- Hugging Face **Static Space**（免费、`sdk: static`、独立沙箱域名 `*.hf.space`）支持 `text/html` inline 渲染与跨域 `iframe` 嵌入，且没有 GitHub Pages 的 1 GB 站点体积限制。

### 启用时的落地步骤
1. **新建 Public Static Space**：在 `huggingface.co/shareRUA` 组织下创建 `shareRUA/previews`（`README.md` 配置 `sdk: static`、`app_file: index.html`），获得静态域名 `https://sharerua-previews.hf.space/`。
   - *注意*：仅在允许对外公开「5 条抽样预览 HTML」时开启为 Public（Private Space 在第三方 `iframe` 中会受浏览器跨域 Cookie 策略限制）。
2. **CI 增量同步预览**：在 `.github/workflows/ci_and_pages.yml` 合入 `main` 时，使用写入 token 将新增/变更数据集的 `<slug>.html` 增量同步到 `shareRUA/previews` 的 `reviews/<slug>.html`（避免每次构建全量重拉全部数据集）。
3. **站点对接改造（改动极小）**：
   - `portal/scripts/build_site.py` 增加可选参数 `--review-base-url`（如 `https://sharerua-previews.hf.space/reviews`），生成 `catalog.json` 时直接写入外部 `review_url`，不再把 `.html` 打进 GitHub Pages 产物；
   - `portal/site/index.html` 的 `openReviewModal()` 对 `https://` 预览链接也补充 `?embed=1` 参数以隐藏重复顶栏。
4. **更远期演进（方案 B）**：当数据集全部公开并统一为 Parquet Standard 后，也可在前端直接调用 Hugging Face Datasets Server API / Parquet Range 动态拉取前 5 条轨迹渲染，连静态 `.html` 预览文件都可省略。

