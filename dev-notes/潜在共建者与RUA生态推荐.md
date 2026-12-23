# ShareRUA 潜在共建者与共同作者总推荐（纯 Agentic 双轨 · 主页版）

> **更新日期**：2026-12-17  
> **个人筛选备注**：你手写的初筛摘录保留在同目录 [合作名单.md](合作名单.md)（未覆盖改动）；本文件为整理后的完整双轨版，并已同步你的两条关键备注（`RoboUniverse-10K` 关联陈天行团队、`RobotWorld` 暂标待评估）。  
> **定位**：基于 ShareRUA 已合入 **PR #23（Embodied First Exam / EFE，10,041 条原生 CLI Agent 轨迹）** 作为标杆，聚焦**真正做 Agentic / RUA 的一线团队与在读学生**（已剔除纯 VLA 连续演示、非控制题目集及自动化 Bot 账号），按 **「手握 Agentic Benchmark」** 与 **「正在做 RUA Agent 本身」** 两条线汇总最高优先级推荐。**全部仅列已核实的个人主页 / GitHub / 项目页（不带邮箱）。**

---

## 先看 3 个“以一顶十”的生态枢纽（最先联动）

| 枢纽 | 定位 | 仓库 / 链接 | 核心维护者主页 | 为什么最优先 |
| --- | --- | --- | --- | --- |
| **Awesome-Robot-Use-Agent** | 全网最全 RUA 百科（871 行，已收录 `starRoboEval`） | https://github.com/kairunwen/Awesome-Robot-Use-Agent (★352) | **Kairun Wen**（CUHK-MMLAB PhD）：https://kairunwen.github.io/ | 提 PR 把 ShareRUA 加进 `Datasets` 板块，直接触达全网 RUA 作者 |
| **Awesome-RUA** | RUA 论文与 X 首发日报 | https://github.com/LambdaHumanoid/Awesome-RUA | **Yilun Chen**（CUHK）：https://yilunchen.com/about · **Zixuan Wang**（HKUST）：https://github.com/Vincent2311 | 同上，双向导流新发论文作者 |
| **Harbor** | **EFE / RoboUniverse-10K / RobotWorld 三巨头共用沙箱** | https://github.com/harbor-framework/harbor (★8,101) | **Alex Shaw**：https://www.alexgshaw.com/ · **Kobe Chen**：https://github.com/kobe0938 | 若支持一键导出 ShareRUA Parquet，所有跑在 Harbor 上的机器人基准都能直接投稿 |

---

## 路线一：Hold Agentic Bench 的人（手握评测环境与大批原生 eval 轨迹）

> **共同背书话术**：Northwestern MLL Lab 的 **Embodied First Exam (EFE)** 已通过 PR #23 将 10,041 条轨迹以 `eval` + `training_eligible: false` + `canary GUID` 合入 ShareRUA（数据留在原作者 HF 命名空间，不污染榜单）。

### 1A. 第一梯队：直接点亮 ShareRUA 高优空白槽位 + Harbor 同底座（必联）

| Benchmark | 机构 / 实验室 | 核心作者主页 / GitHub | 项目 / 仓库 | 现成数据形态 & 切入点 |
| --- | --- | --- | --- | --- |
| **RoboWild** *(填 `robowild` 空白)* | HKU XLANG Lab（OSWorld 团队） | **Junhao Chen**：https://junhaochen.io<br>**Haoyuan Wu**：https://www.haoyuanwu.com | https://github.com/xlang-ai/RoboWild (★135) | HF 目前仅环境资产；341 任务 × 4 本体 ReAct/Coding harness，找作者联合发首发 `eval` 轨迹 |
| **RoboUniverse-10K** *(填 `robouniverse_10k` 空白)* | 清华 + Einsia.AI + 北大 | **高焕昂**：https://c7w.tech/<br>**Wenyi Li**：https://github.com/wenyi-li<br>**Deyao Hong**：https://www.threetu33.top/personal/<br>**Mingju Gao**：https://gasaiyu.github.io/<br>**刘锦坤**：https://github.com/Jzzzi | https://lab.einsia.ai/robo-universe/ | HF 目前仅环境资产；**跑在 Harbor 上**，几乎可复用 EFE 转换管线。**⚠️ 个人备注：作者列含陈天行/陈越/左宇欣，注意后期联动联系** |
| **RoboLab / Astranomy** *(填 `robolab` 空白)* | NVIDIA SRL / ETH | **Jenai Xuning Yang**：https://xuningyang.com<br>**Yannick Metz**：https://yannickmetz.me | https://github.com/NVlabs/RoboLab (★682) | Astranomy 已跑完直接 / agentic / 编排三类策略对比轨迹；*(另：`Show-Harness-Data` 有 130 条 RoboLab 可顺手补)* |
| **RobotWorld** *(Harbor + MCP 同底座 · ⏸ 暂标待评估)* | CUHK / HKUST / PKU | **Chenxin Li**：https://chenxinli001.github.io/<br>**Zhiqin Yang**：https://github.com/visitworld123 | https://github.com/robotworldai/robotworld (★59) | 84 任务 × 5 本体；HF 仅资产/镜像，同样跑在 Harbor + MCP 上，轨迹暂仅官网展示。**⚠️ 个人备注：好像不是很合适，暂缓优先** |
| **RoboDojo** *(已有 PR，深化官方合作)* | HKU / PKU 等联合 | **陈越**：https://yuechen0614.github.io/<br>**陈天行**：https://tianxingchen.com | https://github.com/RoboDojo-Benchmark/RoboDojo (★1,018) | 同组共作已在 ShareRUA 提 PR #31/#33，极易升级为官方共建 |

### 1B. 第一梯队：HF 上**已经公开**可转的 Agentic / 混合型轨迹（可先转或零重传索引）

| Benchmark | 机构 | 核心作者主页 / GitHub | 开源 HF 数据集（协议） | 实测轨迹形态（已抽原始行） |
| --- | --- | --- | --- | --- |
| **RUIBench** | NUS Show Lab | **Zhijun Cao**：https://caozhijun.top/<br>**Yanzhe Chen**：https://chenanno.github.io/ | https://huggingface.co/datasets/showlab/RUIBench-Rollouts (`Apache-2.0`) | **`🟢 纯 Agentic`**：12 接口多轮 `tool_calling`/`code_as_policy`（含带图返回、不含 test）；`<think>` 为空，需按 episode 聚合并打 Parquet |
| **LEAF-Bench** | CUHK-SZ | **Peter X**：https://peter-cuhk.github.io/LEAF/ | https://huggingface.co/datasets/COCOMatrix/LEAF-Bench (`CC-BY-4.0`) | **`🟡 混合型`**：真实 Codex/GPT-6 等 9 模型操控（3,303 集 / ~69 GB）；含精确 `move_eef` 指令回执 + 帧区间 + 失败恢复标注 + 20 Hz 视频，**无原始逐轮对话/CoT**；建议联合作者做 `Custom + Adapter` |
| **OpenCaP** | Forall Labs | **Sajjad Pakdamansavoji**：https://sajjadpsavoji.github.io | https://huggingface.co/datasets/savoji/OpenCaP (`MIT`) | **`🟢 纯 Agentic（code）`**：7,560 集 + 239 条最小修复对（21 开源模型重跑 CaP-X，含 12 轮报错重试） |
| **RoboIntervene** *(⏳ 待上架)* | SJTU / NTU / UMich / 天大 | **Cixiao Zhang** 等（`arXiv:2612.05133`） | 尚未上架 HF（重点盯紧） | **`🟢 纯 Agentic（恢复）`**：论文宣布开源 12,230 条可执行 `tool-call` 恢复轨迹（LIBERO-PRO / RoboTwin 2.0 / RoboDojo） |

### 1C. 第二梯队：高影响力旗舰 Agentic 基准（轨迹还在作者本地，邀联合首发）

- **真机大规模评测（补 `real_humanoid_umi` / 真机赛道）**：
  - **RoboColosseum**（5,699 次真机盲测成对对比 / 124 站点，NUS/UW/HF）— **Shailesh**：https://shailes-h.github.io/ · https://github.com/RoboColosseum/robocolosseum-client
  - **CurrentDojo**（1,000+ 真机人形/灵巧手 trial）— https://current-robotics.com/currentdojo
  - **Inspect Robots / StationeryBench**（真机 YAM 评测，★806）— **Jay Chooi**：https://chojeq.com · https://inspectrobots.org
- **综合多本体 / 编码代理基准**：
  - **CaP-X / CaP-Bench**（ICML 2026，★980，UC Berkeley/Stanford/NVIDIA）— **Justin Yu**：https://uynitsuj.github.io · **Max Fu**：https://max-fu.github.io
  - **EmbodiVerse**（143 本体 × 1,000 任务，★332，清华）— **Haowen Sun**：https://haowensun-me.github.io
  - **EmbodiedSWE**（28 长程灵巧 × 17 本体，★206，CMU/Princeton/Stanford）— https://embodiedswe.github.io/ · https://github.com/zeyushen-yo *(注：HF 上现有 37 库是纯 VLA 扩增演示，找作者要 coding-agent 求解日志)*
  - **RoboARCade**（MuJoCo 长程 RUA，Stanford Sadigh & Bohg）— **Satvik Sharma**：https://satvik1701.github.io/
  - **Embodied Playground (EP)**（410 任务，HKU）— **Chen Feng**：https://winniechen2002.github.io/
  - **SEAR**（330 仿真 + 5 真机 YAM，Princeton/Luma，MIT 代码已开）— **Xinyi Wang**：https://wangxinyilinda.github.io/
- **高契合专项 Agentic 基准（已有现成评测脚本/小批 rollout）**：
  - **LLM-LIBERO**（1,800 条 LIBERO-10 闭环工具调用，UT Dallas）— https://irvlutd.github.io/LLM-LIBERO/
  - **CodeActionBench**（25 RoboTwin 2.0 任务 / 675 次编码代理运行，NTU）— https://codeactionbench.org/
  - **x-as-policies**（Google Research 大规模 harness 消融）— https://github.com/google-research/x-as-policies
  - **RLE-Bench**（48 任务，Georgia Tech）— **Chenxiao Gao**：https://about.gaocx.io
  - **e²RUA / RoboQuiz**（24 双臂 + harness 演化，★231）— **Xiaobao Wei**：https://ucwxb.github.io/
  - **RoboEscape**（复旦长程密室逃脱）— https://fudancvl.github.io/robotics/roboescape/
  - **ICLWorld**（清华数字→物理 ICL）— **Qingle**：https://aoraku.github.io/
  - **The Vase Test**（EPFL 诚实度，含 run records）— https://github.com/freddefokue/vase-test
  - **RoboDojo-Mirror**（北大深研院）— **Hejun Zhang**：https://codeofwhite.github.io/academic/ · **PhysRSI-Eval**（清华）— https://physrsi-eval.github.io/
  - **BiGym 2.0**（帝国理工，编码代理 vs VLA）— **Jesse Zhang**：https://nagi.fun/

---

## 路线二：正在做 RUA Agent 本身的人（RL / 蒸馏 / Tool-Calling / Harness 一线学生）

> **共同切入点**：论文刚发或刚跑完实验，手里有大量多轮 SFT/RL rollout、工具调用与失败恢复轨迹；邀请其以 Parquet 或零重传形式入池（保留作者 HF 归属 + 共署 ShareRUA Technical Report）。

### 2A. 第一梯队：与 ShareRUA 已有直接 PR / 数据交集（立刻邀原作者认领，转化率最高）

| 项目 / Agent | 院校与身份 | 核心学生主页 / GitHub | 与 ShareRUA 交集 |
| --- | --- | --- | --- |
| **PEAR / Robot-Use RL** | MIT EECS PhD（Han Lab） | **Jiaming Tang**：https://jiamingtang.me<br>**Zhuoyang Zhang**：https://zhuoyangz.com<br>**Junxian Guo**：https://github.com/JerryGJX | **ShareRUA PR #3 已合入 `rua-pear` (940 ep)**，邀原作者认领核验并补真机/RL 新分支 |
| **Guava** | UMD PhD | **Xirui Li**：https://xirui-li.github.io/ | **ShareRUA PR #10 (`rua-guava`, 2,268 ep) 原作者**，邀认领补 `layout_id` 后正式合入 |
| **CaPtain** | 中山大学 CS | **Yijia Fan**：https://github.com/waltstephen | **ShareRUA PR #11/#12 原作者**，12 月刚发 v2，邀共同脱敏路径并合入 |
| **Agent as Policy / AGP-Accelerate** | Notre Dame PhD / UCSD | **Mengzhao Jia**：https://jill0001.github.io/<br>**Yang Lin**：https://github.com/Saladly | 真机双臂 YAM 赛道，12 月刚发 5 个真机任务加速实验，邀补传 batched-tool 轨迹 |

### 2B. 第一梯队：2026 年 11–12 月最活跃的 RUA Agent 核心学生（直接补齐最稀缺范式）

| 方向 | 项目 / 仓库 | 院校与身份 | 核心学生主页 / GitHub | 稀缺轨迹资产 |
| --- | --- | --- | --- | --- |
| **原生 Tool-Call + 恢复** | **Physical Agent** | Georgia Tech PhD（LIDAR Lab） | **Rui Yan**：https://jerryyan24.github.io<br>**Junxiao Xu**：https://user7680251.github.io/ | 原生 physical tool-call + teacher reasoning + recovery 分支（代码/数据待发布，最适合联合首发） |
| **统一开源 Harness** | **uni-robot-agent** (★700) | 清华大学 PhD | **Yuxin Zuo** *(兼 RoboUniverse + SimpleVLA-RL 桥梁)*：https://github.com/yuxinzuo<br>**Jiarui Yuan**：https://1rubbishyuan.github.io/<br>**Xingtai Lv**：https://telxt.github.io | 统一开源 harness，可在 runtime 直接加 ShareRUA 导出器 |
| **3D Tool + 实时 RL** | **Fast-RUA** (★679) | 清华 PhD / HKUST-GZ | **Yanjiang Guo**：https://robert-gyj.github.io<br>**Haodong Yan**：https://github.com/Haodong-Yan<br>**Zhide Zhong**：https://github.com/zhide730 | 精简 expert-trace SFT + 仿真 RL + 3D 工具 Qwen RUA |
| **Tool + Python 双模式** | **ORA** (★314) | UCSD PhD（Hao AI Lab） | **Yuanbo Yang**：https://freemty.github.io | tool-call + Python code 双模式，与 ShareRUA v2 架构完全同构 |
| **PEAR 实时加速 RL** | **FlashRobo** (★95) | UIUC / Northwestern PhD | **Xiyuan Yang**：https://xiyuanyang45.github.io<br>**Lingjie Chen**：https://github.com/lingjiechen2<br>**Jianshu Zhang**：https://andyzworks.github.io | 基于 PEAR 的 length-aware RL 紧凑推理轨迹 |
| **Python 蒸馏 + 真机双臂** | **PyRUA-Coder 1.0** | 北大 DAGroup-PKU | **Ruiyang Si**：https://ruiyangsi.github.io/ | Python 代码蒸馏 + 仿真 RL + 真机双臂（12-10 刚发，代码待发布） |
| **原生 ROS 2 编程代理** | **OpenRUA** (★125) | UCL PhD（伦敦） | **Zhaoyang Chu**：https://zhaoyang-chu.github.io | 稀缺欧洲节点 + 原生 ROS 2 工作空间工具轨迹 |
| **安全护栏 + 真机** | **LEASH** | Liverpool / XJTLU PhD（昆山杜克访学） | **Qinfeng Zhu**：https://zhuqinfeng1999.github.io/ | 主动给 Awesome-RUA 提过 PR（社区意识极强），专攻安全护栏拦截纠错 + 真机臂 |
| **干扰中断 / 世界模型预演** | **Tripwire & SyncWorld** | UMass Amherst PhD（Chuang Gan 组） | **Sunli Chen**：https://eeeeeerickkk.github.io/<br>**Yuncong Yang**：https://yyuncong.github.io | 人类干扰下自编程中断恢复（含真机）+ 世界模型预演 |

### 2C. 第二梯队：其余活跃 RUA Agent 一线学生 & 开源真机栈

- **RoboHarness-RL**（Adelaide AIM Lab，澳洲节点）— **Liyang Li**：https://li-liyang.github.io/
- **Embo-Harness**（NTU MMLab，新加坡节点）— **Xiao-Ming Wu**：https://dravenalg.github.io/
- **RoboVerify**（Stanford，几何自验证）— **Yize Liu**：https://yzliu84.github.io/
- **JustRUA**（GPT-6 RUA 系统对照）— **Zefan Wang**：https://zefanw.github.io/JustRUA/
- **Neso**（★157，树搜索 RL + 真机 OpenARM）— **Kun Xiang**（中山）：https://kun-xiang.github.io/ · **Bohan Hou**（山大）：https://github.com/hbhalpha
- **StageCraft**（直接跑在 RoboDojo 沙盒预演）— https://yy-yi.github.io/StageCraft/
- **Cléo**（UC Berkeley BAIR，Robot-Dev 高热博士生）— **Junyi Zhang**：https://junyi42.com
- **Hebbian RUA**（★153，SO-101 低成本真机工具调用）— **Kingston Kuan**：https://kingstonkuan.com/ · https://hebbianrobotics.com/
- **HUD rua**（统一 `move` 可回放轨迹）— **Theophile Soulie**（McGill）：https://github.com/SoulieTechnologies · https://rua.hud.ai
- **独立蒸馏开发者** — **Ishan Nagpal**（GPT-6 Astra → Qwen3.5-4B，可回放失败分析）：https://www.ishannagpal.com/robot

---

## 一句话建议：第一周先动哪 10 个？

1. **生态互链（2 个 PR）**：`kairunwen/Awesome-Robot-Use-Agent` + `LambdaHumanoid/Awesome-RUA`（把 ShareRUA 挂上去）。
2. **已有 PR 认领（3 家）**：**PEAR**（MIT）、**Guava**（UMD）、**CaPtain**（中山）。
3. **Hold Agentic Bench 头部（3 家，拿 EFE PR #23 做样板）**：**RoboWild**（HKU XLANG）、**RoboUniverse-10K**（清华/Einsia，Harbor）、**RobotWorld**（CUHK/HKUST，Harbor）。
4. **RUA Agent 首发 + 现成可转（2 家）**：**Physical Agent**（GaTech，首发联合收录）+ **RUIBench**（NUS Show Lab，已开源 10.5 万行 Apache-2.0，顺带问 `Show-Harness-Data` 的 130 条 RoboLab）。
