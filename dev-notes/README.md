# ShareRUA 协同开发工程上下文目录（临时纳入 Git 跟踪）

本目录（`dev-notes/`）用于协同开发阶段沉淀项目进度、页面设计决策、规范演进与交接上下文。当前已纳入 Git 跟踪便于多人/多端协作，后续对外发布前可整体从 Git 历史中清理移除。

## 公开页面与文档文案铁律（必读，严禁反复踩坑）

1. **严禁写防守性免责声明、口径辩解与内部审计/调试文案**：
   - 不要在面向社区的页面、卡片、表格或 README 开头写类似「下载量不影响积分和署名」「每行按仓库去重，合作者共享同一仓库数据」「历史不足 7 天，暂按近 30 天下载排序」「覆盖 23/51 · 2026-12-23 UTC」「覆盖 0/15」等防守或内部统计口径文字。
   - 公开页面只直接展示干净的核心信息与数字；必要补充放悬停 tooltip 或下沉到专门规则文档。
2. **不要把过度承诺的固定套话挂在榜单头部**：
   - 避免在榜单标题下写死「每位合并贡献的社区成员都会自动展示于此，并共同署名 ShareRUA Technical Report」这类一刀切承诺句；保持简洁克制。
3. **贡献者与机构署名规范（同步已写入 `datakit/docs/submission.md`、`AGENTS.md` 与 `share-concierge/SKILL.md`）**：
   - 个人直接投稿填个人姓名；社区整理的外部公开论文/项目统一填**工作简称 / 团队名**（如 `CaPtain Team`、`EP-100 Team`、`RAX Team`、`Agent as Policy Team`、`PEAR Team`），不填单个论文作者名，更**严禁**填全体作者串（如 `Mengzhao Jia, Yang Lin, Xixin Zhang, Zhihan Zhang and Meng Jiang`、`Runhan Huang and the RAX team`）；
   - `affiliation` **只填单个简洁机构**；多单位合作论文/项目**只记第一作者的第一机构**（如 `Harvard University`、`HKU`、`CUHK MMLab`），**严禁**填多所高校长串（如 `Harvard University, NVIDIA, UC Berkeley, MIT and Stanford University`）或数据集/基准名串（如 `NVIDIA GR00T, VLA-Arena, LIBERO and RoboTwin`）；完整多作者与多单位致谢放到 `source_dataset_url` 与 `README.md`；
   - 门户统计口径：顶部 KPI「贡献者 / 团队」「参与机构 / 实验室」只计直接贡献者，社区整理收录的外部工作原作者在榜单中正常展示并标 `*` 角标与底部脚注。
4. **首页结构与排版习惯**：
   - 首页默认顺序：**数据总览** → **热门数据集** → **社区贡献榜** → **已收录轨迹数据集**；
   - 机构条必须保持单行清爽，优先展示真实机构 Logo，避免裸字母占位和长文本多行溢出；
   - 卡片内统计数字统一居中对齐，与「数据总览」KPI 视觉保持一致；
   - Tab 2 不再展示「待认领整理的公开轨迹源」大表。

## 文档索引

| 内容 | 入口 |
| --- | --- |
| 项目当前进度、UI/交互设计决策与提交记录 | [项目进度与设计决策.md](项目进度与设计决策.md) |
| 网页前端交接规范与协作边界 | [WEB_HANDOFF.md](WEB_HANDOFF.md) |
| 真实 RUA 数据端到端模拟测试报告 | [02_真实数据端到端模拟报告.md](02_真实数据端到端模拟报告.md) |
| 数据集 PR 核查与状态台账（已合并 / 待修 / 抽检发现） | [数据集PR核查与状态台账.md](数据集PR核查与状态台账.md) |
| PR 问题追踪与整改方案（CI 漂移 / 拦截根因 / 逐项定案） | [PR问题追踪与整改方案.md](PR问题追踪与整改方案.md) |
| 潜在共建者与 RUA 生态推荐（Hold Agentic Bench / 在做 RUA Agent 双轨·主页版） | [潜在共建者与RUA生态推荐.md](潜在共建者与RUA生态推荐.md) |
| 开源数据收录与 HF 收藏台账（7 外部 Public / 9 组织 Public / 18 Private 待公开） | [开源数据收录与HF收藏台账.md](开源数据收录与HF收藏台账.md) |
