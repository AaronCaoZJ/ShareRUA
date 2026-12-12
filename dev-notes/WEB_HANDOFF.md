# ShareRUA 网页前端优化交接文档（并行 Terminal 专用）

本文件用于让第二个交互终端（`agy -i`）零损耗继承 ShareRUA 主页（`portal/site/`）的全部设计共识、文案定稿与工作边界。

---

## 1. 你的工作边界（非常重要）

- **只修改 `portal/site/` 目录下的网页代码与样式**（主要是 `portal/site/index.html`、`portal/site/assets/`）。
- **不要修改** `datakit/`、`portal/registry/`、`portal/scripts/`、`portal/tests/`、`contributions/`、`.github/`（这些由另一侧终端维护）。
- **严禁执行 `git push`、HF 上传或创建 GitHub PR**；如需本地提交，请先和用户确认，author 固定 `JinhuiYE <jinhuiyes@gmail.com>`。
- **本地实时预览已就绪**：
  - 预览地址：`http://127.0.0.1:8766/#explore`（由 `portal/site/` 提供服务，如果端口未启动可在仓库根目录运行 `python3 -m http.server 8766 --bind 127.0.0.1 --directory portal/site`）。
  - 注意：`portal/site/data/`、`portal/site/reviews/`、`portal/site/contracts/` 属于 git 忽略的生成产物，由 `python3 portal/scripts/build_site.py` 生成，不要提交进 Git。
  - 如果需要临时用真实模拟数据预览页面效果，可以跑 `python3 datakit/scripts/pack_submission.py workspace/sim_yam_real_10`（会刷新本地 git-ignored 的 `portal/site/data/` 和 `portal/site/reviews/`，预览完记得删掉临时 `contributions/sim_*` 并重跑 `python3 portal/scripts/build_site.py`）。

---

## 2. 已定稿的品牌与文案规范（除非用户明确要求，不要改坏）

1. **标题定位**：
   - 中文：`ShareRUA · 机器人交互轨迹共享社区`
   - 英文：`Open Robot-Use Data Hub`
   - Logo：`portal/site/assets/sharerua-logo.svg`（已替换为闭环风格 SVG）。
2. **Hero 宣言核心定稿**：
   - 主线表达：「我们相信丰富多样的 RUA 交互轨迹是训练通用具身智能的重要数据，而大量大家在研究 Robot Harness / RoboRSI / RUA 过程中的各种交互、评测、RL rollout 轨迹，在实验结束后往往散落在各个实验室的硬盘里，难以跨平台复用。ShareRUA 希望改变这件事，把分散在仿真与真机上的多轮轨迹汇成开放共享的数据池。你保留数据的完整开源归属，我们用统一规范与校验确保每一条轨迹真正可用。」
3. **硬性文案风格约束**：
   - **禁用破折号（`——` / `—`）**（用户明确觉得 AI 感太强）。
   - **Code Agent 品牌中立**：不要点名绑死 Claude Code / Codex，统一泛称 Code Agent（按钮上直接写「贡献轨迹」，不带括号品牌名）。
   - **激励说明保持精简**：公开贡献者榜单 / HF 归属保留 / 技术报告共同署名，采用紧凑胶囊 + hover 悬浮解释，不要把 Hero 撑太高。

---

## 3. 已定稿的交互与信息架构共识

1. **视觉克制**：不要用五颜六色的色块表示优先级（用户嫌太花），整体保持干净、克制、专业的技术社区质感。
2. **需求榜单（Wishlist，共 20 个基准，来自 `portal/registry/benchmarks/*.json`）**：
   - 每张卡片展示核心规模、已收录进度、核心按钮（`征集详情` 弹窗、`复制指令`、卡片翻转查看贡献者与链接）。
   - **翻转卡片背面返回按钮**：只显示返回图标（不要文字换行）。
   - **收集要求 / Holdout / 评测分离提示**：悬浮展示摘要，点击可进详情弹窗（Detail Modal）。
   - **评测集口径**：表达为「注意分离到 eval 分组」（不是不征集，而是 train 与 eval 严格分开）。
   - **真机两类分层**：`success_complete`（成功完成目标）与 `goal_directed_partial`（正确接近目标）严格分开收录，每 setup 上限 20 条。
   - **动作空间声明**：Wishlist 里的只是参考，鼓励以 `delta EEF` / `骨架 pose` 等有物理意义的表示为主，允许用户在自己的 `contract.json` 自定义动作空间并在卡片上如实展示。
3. **权限与认证模型（最新架构）**：
   - `contributions/<slug>/` 为贡献者不可变提交；官方收录与替换状态（`in_sharerua_collection`、`maintainer_verified`、`verified_at`、`verified_by`、`superseded_by`）唯一来源于维护者专属的 `portal/registry/verified.json`。
   - `portal/site/data/catalog.json` 里每条数据集现在额外提供 `maintainer_verified`、`verified_at`、`verified_by` 字段，前端如需要区分「本地预览 / 已认证收录」可直接读取。

---

## 4. 历史上下文参考（仅按需查阅）

- 项目进度与设计决策记录：`dev-notes/项目进度与设计决策.md`
- 真实数据端到端模拟报告：`dev-notes/02_真实数据端到端模拟报告.md`
