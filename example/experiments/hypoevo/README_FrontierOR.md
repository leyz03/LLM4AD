# FrontierOR Challenge 工作流：组员指南

这套代码是我们参加 FrontierOR Challenge（Main 赛道）用的 LLM 工作流。对每一道运筹优化题，LLM 先写出求解程序 `solve.py`，再由进化搜索不断改进。框架基于 LLM4AD。搜索方法是我们自己写的 HypoEvo，带硬约束；EoH 和 PartEvo 用作对照基线。

比赛规则中最要紧的三条：

- **交上去的算法必须由工作流生成，不能手改。** 要改进结果，只能改工作流本身（提示词、搜索、评估），不能改 `algorithms/` 里的程序。
- **Stage 2 的 Main 赛道要提交工作流源码**，也就是这里的代码，所以这些代码必须能让别人照着跑起来。
- **私有实例不能提取、重建或传播。**

文中的路径：以 `llm4ad/`、`GUI/` 开头的相对于仓库根目录，其余的相对于 `example/experiments/hypoevo/`。代码位置写成“文件 + 函数名”，不写行号，因为行号会变。

**目录**

1. 总体流程：agent 是怎么组织的
2. 每一级具体怎么做、代码在哪
3. 针对这个比赛的适配：已经做的和还必须做的
4. 第一次配置
5. 跑测试
6. 跑完整流程的命令
7. 每个 run 的输出
8. 演化树网页
9. 注意事项
10. 已知问题

---

## 1. 总体流程：agent 是怎么组织的

一道题从下载到提交，分成 7 级。橙色的两级调用 LLM，其余各级都是确定的代码；虚线框是外部输入、可选的一级或旁路。

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 420}}}%%
flowchart TB
    L0["第 0 级 比赛环境（官方）<br/>uv run frontieror init<br/>产物：题面、公开实例、checker、Python 3.14 环境、DATA_LOADER"]
    L1["第 1 级 接入题目<br/>frontieror_round.py · frontieror_task.py<br/>产物：frontieror/references/题目.json、任务配置、本地评测器"]
    L2["第 2 级 种子程序<br/>frontieror_seeds.py：LLM 写 solve，失败就带着结果让它修<br/>产物：seeds/frontieror_题目_seed.json（4 个名额，最多 16 次调用）"]
    L3["第 3 级 生成实例（目前只有 4 道题有生成器）<br/>frontieror_prepare.py · frontieror_generator_check.py<br/>产物：search 10 个 + confirm 24 个实例，solutions.json"]
    L4["第 4 级 进化搜索<br/>run_experiment.py → HypoEvo（hypoevo_hard），循环见 4.2 的图<br/>产物：best.py、candidates / gates / trials.jsonl、state.json"]
    L5["第 5 级 选定与写回<br/>frontieror_finalize.py --pick … --write --test<br/>产物：starter 的 algorithms/题目/solve.py，报告在 outputs/frontieror_final/"]
    L6["第 6 级 提交（人工，先和全队确认）<br/>uv run frontieror submit --wait<br/>结果：每个私有实例的分数或失败原因，每队每天 1 次"]
    HF[("Hugging Face 公开数据集<br/>公开实例的 Gurobi 解，逐字节相同才用")]
    KEY[(".env 里的 LLM<br/>DeepSeek 等，可写多组 key")]
    BL["对照基线 EoH / PartEvo<br/>同一份种子、同样的调用预算，不经过 G2–G4"]
    VIEW["旁路：演化树网页<br/>GUI/evotree 读 candidates + gates"]

    L0 --> L1 --> L2 --> L3
    L3 -->|"spec 加 generated 后进入搜索"| L4
    L2 -.->|"没有生成器的题"| L4
    L4 -->|"候选 + 冠军"| L5
    L5 -->|"写进 starter 的 algorithms/"| L6
    HF --> L1
    KEY --> L2
    KEY --> L4
    BL -.- L4
    L4 -.-> VIEW

    classDef llm fill:#fff1ea,stroke:#ff4f00,stroke-width:2px,color:#111
    classDef side fill:#f4f5f6,stroke:#9aa0a8,stroke-dasharray:5 4,color:#111
    class L2,L4 llm
    class L3,HF,KEY,BL,VIEW side
```

同样两张图的网页版在 `frontieror/workflow.html`，下载后用浏览器打开即可（不联网也能看）。网页版标出了每一级的外部输入和产物，还有第 4 级循环的大图。

**分工原则：LLM 只负责提出想法和写代码；程序能不能运行、能不能进种群、能不能当冠军、最后交哪一个，全部由代码按事先定好的规则判断。** 硬约束写在代码里，提示词只负责把证据（checker 的报错、每个实例的结果、反例）带给模型。

LLM 在工作流里扮演以下几种角色，其余环节都不调用 LLM：

| 角色 | 在第几级 | 看到什么 | 交出什么 | 提示词在哪 |
|---|---|---|---|---|
| 种子作者 | 2 | 题面、接口、已经写过的思路 | `<concept>` + 完整的 `solve` | `frontieror_seeds.py` 的 `INIT`、`AVOID` |
| 种子修复 | 2 | 上一版回复、每个实例的结果 | 修好的 `solve` | `REPAIR`、`GATE`、`NO_CODE` |
| 精确模型作者（可选） | 3 | 题面 | 小实例的 MIP/CP 模型 | `EXACT`、`NOT_EXACT` |
| 假设提出者 | 4 | 父代代码、实验记录 | 假设（JSON，5 个字段） | `llm4ad/method/hypoevo/prompt.py` 的 `reflection_prompt` |
| 实现者 | 4 | 父代、记录、假设或总结 | `<concept>` + 代码 | `generation_prompt` |
| 总结者 | 4 | 最近的实验记录 | 不超过 250 词的总结 | `summary_prompt` |
| 修复者（G2/G4） | 4 | 失败的程序、checker 报错 | 修好的程序 | `repair_prompt` |
| 诊断者（G3） | 4 | 冠军程序、反例 | 哪条规则排除了更好的解 | `diagnosis_prompt` |
| 反例修正（G3） | 4 | 诊断、实例、更好的解 | 修正后的程序 | `generation_prompt('counterexample')` |

## 2. 每一级具体怎么做、代码在哪

### 第 0 级：比赛环境（官方 starter）

在 starter 里运行 `uv run frontieror init`（见第 4 节），它会下载：

- `frontieror-starter/data/problems/<题目>/problem.json`：题面、实例和解的格式、优化方向、checker 的路径
- `.../instances/index.json`：公开实例和每个实例的时限
- `.../checker/feasibility_check.py`：官方 checker
- `frontieror-starter/.envs/`：比赛用的 Python 3.14 环境；预装包的列表在 `data/image/image.json`
- `frontieror-starter/toolkit/src/frontieror/tools.py` 里的 `DATA_LOADER`：官方拼在 `solve.py` 后面的读写代码

这一级不是我们的代码，后面每一级都从这些文件读题。

### 第 1 级：接入题目（参考值和本地评测器）

**参考值。** 官方用一个不公开的参考值计分，本地需要一个替代。`frontieror_round.py` 的 `main()` 对每道题这样做：

1. 用 `hf_references()` 从公开数据集（Hugging Face 上的 `frontieror/FrontierOR`）下载公开实例的 Gurobi 解。只取和本地实例文件逐字节相同的实例，并用这道题的 checker 重新算一遍目标值。结果写入 `frontieror/references/<题目>.json`。
2. 把这道题写成配置里的一个 task spec（`config_frontieror_round.json`，`"kind": "frontieror"`）。如果 `seeds/frontieror_<题目>_<seed>.json` 已经存在，就一并写进去。
3. 没有 checker 或缺参考值的题会被排除并打印出来（这是第 3 节的 M4）。

**本地评测器。** `frontieror_task.py` 的 `FrontierORTask` 按官方沙盒的方式运行程序，并按官方公式计分。候选代码从不在搜索进程里执行。

- `__init__`：
  - 读题面、实例列表和参考值。spec 里有 `"generated"` 时，把生成实例里的 search 部分加进搜索集，confirm 部分作为单独的 `confirm` 集（供 G4 使用）。
  - 允许的模块 = 官方镜像预装包 + `STDLIB_MODULES`。
  - 给 LLM 的题目描述 = 题面 + 格式 + `DESCRIPTION` 模板里的要求：留出 10% 时间余量、求解器最多 2 线程、时间不够时返回当前最好的可行解、`objective_value` 必须和决策一致、不能写死实例数据。
  - `protocol_id` 是题面、checker、实例、参考值、环境和资源限制的哈希。分数只在同一个 protocol 内互相比较。
- `evaluate_program(code, instances=None, limit_scale=1.0)`：
  - 先过接口检查。
  - 再用线程池同时跑各个实例（`instance_jobs`，默认全部同时跑）。
  - 返回 `{score: 实例平均分, instances: {实例: {status, message, objective, score, wall_s, peak_mb, …}}, feasible_instances, protocol_id}`。
- `run_instance()`：一次运行的完整过程。
  1. 把 `solve.py` + 官方 `DATA_LOADER` 写进一个只读临时目录。
  2. 用比赛的 Python 3.14 运行 `solve.py --problem … --instance … --output … --time-limit …`。
  3. 用 `cpu_slot()` 通过文件锁领 2 个没人占用的核，再用 `taskset` 绑上，并设 `OMP_NUM_THREADS=2`。
  4. `run()` 到时限就杀掉进程，同时采样内存峰值，超过 4096 MB 记为崩溃。
- `outcome()` 和 `run_checker()`：给出和官方相同的状态：`ok`、`timeout`、`crash`、`no_output`、`too_large`、`invalid_json`、`invalid_format`、`infeasible`、`checker_error`。
- `instance_score()`：官方公式。参考值 / 目标值（最大化题反过来），上限 2，失败记 0。一个程序的分数是实例平均分。
- 接口检查是 `llm4ad/method/hypoevo/hypoevo.py` 的 `validate_program()`：
  - 顶层只能有 import 和入口函数 `solve`，签名不能改；
  - 只能 import 允许的模块；
  - 禁止 `open`、`exec`、`eval`、`__import__` 等调用和双下划线属性。
  - 不过检查的程序是“无效”的，没有分数。能运行但失败的程序是“有效、0 分”。

### 第 2 级：种子程序

题目模板只返回空解（0 分），而且规则不允许手写算法，所以初始程序也要由 LLM 写。代码在 `frontieror_seeds.py` 的 `make_seeds()`，做法和官方 starter 自带的 agent 一样：

1. **一个名额，一次请求。** 发给模型的是题目描述 + 接口；如果前面的名额已经有程序，就附上它们的思路（`AVOID`），要求这次换一种核心方法。
2. 从回复里取出代码，用 `task.validate()` 做接口检查。不通过就把原因（`GATE`）发回去。
3. 用 `as_methods_see_it()` 按 EoH/PartEvo 重建程序的方式改写一遍，然后评测。之后所有方法看到、评测的都是这个形式。
4. 有实例失败时，把每个实例的结果（`report()`）连同上一版回复一起发回去，让模型修复（`REPAIR`），最多 3 次。
5. 每个名额保留它最好的一次尝试，只要分数大于 0。

默认每个文件 4 个名额，最多 16 次调用。输出：

- `seeds/frontieror_<题目>_<seed>.json`：每个种子的 algorithm、code、search_score、feasible_instances、attempts。
- `outputs/frontieror_seeds/<题目>/<seed>/` 下的 `attempts.jsonl`（每次尝试）、`llm_trace.jsonl`、`meta.json`。

种子只在公开实例上测，不看生成实例，因为生成实例是从这些种子筛出来的。三种方法（HypoEvo、EoH、PartEvo）共用同一份种子。

`--exact` 是另一种模式：要求模型写小实例的精确模型（MIP/CP，求证最优），在最小的公开实例上测，直到达到参考值。这些程序不当种子用，只在第 3 级用来给小实例提供参考解和反例。

### 第 3 级：生成实例（目前 4 道题）

公开实例每题只有 1–2 个，tiny 实例上所有种子都是满分，搜索拿不到信号。所以我们为 `fischetti1998`、`cordeau2006`、`hoffman1993`、`barnhart2000` 写了生成器。生成器只用题面和公开实例的格式，随机种子用我们自己的，不重建主办方的实例。

**生成器**：`frontieror_generators.py`

- `sample_certified(题目, rng, i)` 返回第 i 个实例：`(标签, 实例, 构造时已知的可行解或 None)`。每 4 个实例中有 1 个是小实例。
- 每道题的生成函数：`gen_op`（fischetti1998，定向越野问题）、`gen_darp`（cordeau2006，拨号叫车）、`gen_spp`（hoffman1993，集合划分，先埋一个可行划分）、`gen_odimcf`（barnhart2000，整数多商品流）。
- hoffman1993 的难度类别按序号分配，不随机抽，所以两批实例的结构比例相同。
- `compare()`：把公开实例的特征和生成器的分布做比较。

**准备实例**：`frontieror_prepare.py` 的 `prepare()`

1. 检查是否像公开实例：公开实例的特征落在生成器 1%–99% 范围之外的，不能超过 20%，否则直接停止。
2. 生成一池实例，默认数量是所需实例的 3 倍，并检查格式字段（`missing_fields()`）。
3. 在每个实例上跑所有种子程序（小实例上再加精确模型），并用 checker 检验构造时埋下的解。
4. 如果这道题有参考求解器（`frontieror/reference_solvers/<题目>.py`，目前只有 hoffman1993：CP-SAT，2 核，默认 600 s），就用它校准：它解不出的实例丢掉。官方也只保留 Gurobi 能解的实例。
5. 只保留至少有一个被 checker 接受的解的实例。参考值取所有已知解里最好的目标值。
6. `split()` 分成搜索集和确认集，默认 10 + 24。“难”实例（某个种子失败、另一个程序解出）优先放入，但最多占每个集合的一半；其余实例按规模和布局轮流取。

输出在 `outputs/frontieror_generated/<题目>_<seed>/`：

- `index.json`：每个实例的划分、标签、各种子的状态、参考值。
- `solutions.json`：每个实例目前最好的解，G3 用它当反例。
- 实例文件。

**验收**：`frontieror_generator_check.py`，不调用 LLM。换了生成器以后、搜索之前必须先跑。它用两个独立的随机种子各生成一批实例，让同一组程序（种子程序 + `--extra` 指定的程序）跑两批，检查以下 5 条。阈值都是事先定好的。

| 检查 | 要求 |
|---|---|
| C1 可复现 | 同一个种子生成逐字节相同的实例 |
| C2 合法 | 字段齐全，构造时的解被 checker 接受 |
| C3 像公开实例 | 公开实例的特征落在生成器 1%–99% 范围之外的不超过 20% |
| C4 已校准 | 报告参考求解器丢掉的比例，以及没有任何程序能解出的实例比例 |
| C5 稳定 | 两批实例对程序的排名一致：Spearman ≥ 0.6；没有显著相反的结论；每个程序的失败率在两批之间相差 ≤ 0.15 |

**怎么进入搜索**：在 task spec 里加 `"generated": "outputs/frontieror_generated/<题目>_<seed>"`，然后：

- 搜索集 = 公开实例 + 生成的 search 实例；
- G4 用 confirm 实例；
- G3 用 `solutions.json` 里的解（`FrontierORTask.known_solutions()`）。

### 第 4 级：进化搜索

#### 4.1 一个 run 怎么启动：`run_experiment.py`

- **`main()`**：
  - 读配置，把（题目 × 方法 × seed）展开成一组 run。每个 run 用 `--worker` 单独起一个子进程，超过 `worker_timeout` 就杀掉；`--jobs` 设同时跑几个 run。
  - 每个 run 的输出目录是 `outputs/<目录>/<题目>/<方法>/<seed>/`。
  - 配置的指纹存在 `resolved_config.json` 里，换了配置或代码就不能写进同一个输出目录。
  - 已完成的 run 会跳过。有一个 run 没完成，就不再启动新的（避免继续花钱）。
  - 默认只做 dry run，`--smoke` 用假 LLM，`--run` 才真正调用 LLM。
- **`run_worker()`**，一个 run 的过程：
  1. `task_for()` 建 `FrontierORTask`，先评测一次模板，确认评测器能用。
  2. LLM：`HttpsApi`（`llm4ad/tools/llm/llm_api_https.py`）外面套一层 `BudgetedLLM`（`llm4ad/method/hypoevo/runtime.py`，负责数调用次数、记录 `llm_trace.jsonl`）。
  3. 读入 spec 的 `seed_population`，按 LLM 回复的同样方式整理种子代码。
  4. 按方法建搜索：
     - `VARIANTS` 里的 HypoEvo 各变体；比赛用 `hypoevo_hard`，即 `constraints=True`。
     - `hypoevo_hard` 会额外建 `Constraints(confirm=confirm 集, known=train.known_solutions(), **config['constraints'])`。
     - EoH 和 PartEvo 是对照基线。
  5. 搜索结束后，如果 spec 定义了 test 集就在上面测一次，然后写 `best.py` 和 `result.json`。

#### 4.2 HypoEvo 的主循环：`llm4ad/method/hypoevo/hypoevo.py`

比赛用 `hypoevo_hard`（`constraints=True`）。下图是它的主循环：每一圈产生一个候选，直到 LLM 调用次数用完。橙色是调用 LLM 的步骤，粗框是硬约束的判定。

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 420}}}%%
flowchart TB
    SEED["登记种子 _register_initial_programs<br/>逐个评测，过 G2；不调用 LLM"]
    TPL["种群为空时：题目模板（空解）评测后进种群"]
    FIRST["定第一个冠军 _first_champion<br/>种子按分数从高到低跑 G4；失败的送修复"]
    MORE{"LLM 调用次数还有？"}
    DONE["结束：交出冠军<br/>没有冠军 → _fallback：失败最少的，再比分"]
    OP["选算子 _next_operator<br/>G3 有可用的缺陷且上一步不是反例 → counterexample<br/>否则在 reflection / summary / cross 之间轮换"]
    GAP["G3 找结构缺陷 _next_gap<br/>冠军比已知最好解差 0.002 以上，0.2 倍时限重跑仍一样<br/>（程序自己找到的解不算）"]
    PAR["选父代 NichePopulation.select<br/>随机一个生态位，3 选 1 锦标赛；cross 再从别的生态位取一个<br/>分出生态位之前：一律 reflection，父代随机"]
    CTX["拼上下文 context()<br/>题面 · 父代的代码和分数 · 最多 6 条实验记录<br/>全局总结（仅 summary）· 父代 0 的逐实例结果"]
    MEM[("实验记忆 memory.py<br/>trials.jsonl；Wilcoxon 门槛：增益减 0.005")]
    CALL["调用 LLM<br/>reflection 2 次：先提假设，再写代码<br/>summary 1 次（总结过期时再加 1 次）· cross 1 次 · 反例 2 次：先诊断，再修正"]
    GATE{"接口检查 gate()"}
    BAD["无效候选：只许 solve 和允许的模块，不通过就没有分数，只写日志和记忆"]
    EVAL["评测 evaluate_program<br/>绑 2 核、真实或缩短的时限、4 GB<br/>→ trials.jsonl · candidates.jsonl"]
    G2{"G2：有搜索实例失败？"}
    REP["修复 _repair<br/>带着 checker 的报错，最多 2 次"]
    REJ["拒绝；没有零失败程序时，失败最少的一个独自当替补"]
    ADM["进种群 _admit → register<br/>去掉重复代码，按生态位配额保留高分"]
    G4["G4 挑战冠军 _challenge<br/>分数高于冠军 → 重测取平均仍更好<br/>→ 确认集轮流取 12 个，单侧 Wilcoxon p 小于 0.05，全部确认实例零失败"]
    NEW["新冠军，或保持原冠军<br/>写 gates.jsonl"]
    NEXT(("下一圈"))

    SEED --> FIRST
    SEED -.->|"种群为空"| TPL -.-> FIRST
    FIRST --> MORE
    MORE -->|"否"| DONE
    MORE -->|"是"| OP --> PAR --> CTX --> CALL --> GATE
    GAP -.-> OP
    MEM -.-> CTX
    GATE -->|"不通过"| BAD
    GATE -->|"通过"| EVAL --> G2
    EVAL -.->|"写入账本"| MEM
    G2 -->|"是"| REP
    REP -->|"修好的程序重新评测"| EVAL
    REP -->|"2 次后仍失败"| REJ
    G2 -->|"否"| ADM --> G4 --> NEW
    G4 -->|"重测或确认时失败"| REP
    BAD --> NEXT
    REJ --> NEXT
    NEW --> NEXT
    NEXT --> MORE

    classDef llm fill:#fff1ea,stroke:#ff4f00,stroke-width:2px,color:#111
    classDef gate fill:#ffffff,stroke:#111,stroke-width:3px,color:#111
    classDef side fill:#f4f5f6,stroke:#9aa0a8,stroke-dasharray:5 4,color:#111
    class CALL,REP llm
    class G2,GAP,G4 gate
    class TPL,MEM,BAD,DONE side
```

修复也算一次候选，同样要过 G2 和 G4。下面逐项说明。

**`HypoEvo.run()`：**

1. **登记种子**（`_register_initial_programs`）：评测每个种子，不调用 LLM；`hypoevo_hard` 下种子也要过 G2（`_admit`）。
   - 一个种子也没进种群时（没有种子，或每个种子的评测都没有给出分数），把题目模板（返回空解）评测后放进种群，让搜索有一个父代可用。种子只是有实例失败时不会走到这一步：G2 会让失败最少的那个先当替补。
2. **定第一个冠军**（`_first_champion`，仅 `hypoevo_hard`）：从分数最高的种子开始，依次尝试 G4。G2 没通过的种子，在种群还太小时送去修复。
3. **循环到预算用完**：每一步先由 `_next_operator()` 决定算子，再由 `_step()` 执行。
4. **结束**：返回冠军；没有冠军时，返回 `_fallback()` 选出的程序。同时写 `state.json`。

**算子怎么选**（`_next_operator`）：

- 平时按 `operators[attempts % 3]` 在 reflection、summary、cross 之间轮换（`attempts` 是已经产生的候选数）。
- G3 找到可用的结构缺陷时，改走 counterexample，但不会连续两次。
- 种群还没分出生态位之前（成员数少于 `partitions`），一律走 reflection，父代随机挑。
- 探索步（`explore.py`）只在 `hypoevo_x` 一类变体里打开，`hypoevo_hard` 不用。

**一步做什么**（`_step`）：

1. **选父代**：`population.py` 的 `NichePopulation.select()` 先随机选一个生态位，在里面做 3 选 1 的锦标赛。cross 再从别的生态位加一个父代。
2. **拼上下文**（`prompt.py` 的 `context()`），包括：
   - 题目描述、接口；
   - 父代的代码、思路和分数；
   - 最多 6 条实验记录（`memory.retrieve`）；
   - 只有 summary 步才附上全局总结；
   - `hypoevo_hard` 再附上父代 0 在每个实例上的结果（`constraints.profile`）。
3. **调用 LLM**：
   - reflection：调用 2 次。第 1 次只提假设（observation / mechanism / intervention / prediction / risk，由 `parse_hypothesis` 解析）；第 2 次按假设写代码。
   - summary：调用 1 次。总结过期时（每 `summary_interval` 条新记录），先多调用 1 次重写总结。
   - cross：调用 1 次。
   - counterexample：调用 2 次，先诊断，再修正。
4. **取代码、做接口检查**：从回复中取出 `<concept>` 和唯一的代码块（`single_code_block`），再过 `gate()`，也就是 `validate_program()`。
5. **评测**：`_evaluate()` → 第 1 级的 `evaluate_program()`。
6. **记录**：`memory.add()` 写入 `trials.jsonl`（见 4.4）。
7. **决定进不进种群**：
   - 不带约束时用 `population.register()`：去掉代码相同的程序，按生态位配额保留分数高的。
   - 带约束时用 `_admit()`（G2）。
8. **写日志**：`candidates.jsonl` 和 `population.jsonl`。
9. **硬约束**：带约束时进入 `_enforce()`，失败就修复，通过就挑战冠军（见 4.3）。

**生态位**：

- 成员数第一次达到 `partitions` 时，用当时成员的代码作为锚点。
- 每个程序的特征 = 它和各锚点的 CodeBLEU 相似度，经过标准化和 PCA 后，用 KMeans 分成 `partitions` 个生态位。
- 种群总容量是 `population_size`，平均分给各生态位。

#### 4.3 硬约束 G2 / G3 / G4：`constraints.py` + `hypoevo.py`

| 约束 | 规则 | 代码 | `gates.jsonl` 里的判定 |
|---|---|---|---|
| G2 不失败才能进种群 | 在任何一个搜索实例上失败，就不进种群，带着 checker 的报错（`failure_report`）退回给模型修复（`_repair` + `repair_prompt`），最多 2 次。没有零失败程序时，让失败最少的一个独自当替补，等第一个零失败程序出现后再离开 | `_admit`、`_enforce`、`_repair` | `passed`、`rejected`、`stand_in` |
| G4 冠军要经过确认 | 分数超过冠军的成员先重测一次，有失败就修复，并移出种群（还没有冠军时的唯一成员除外）；两次取平均后不再更好就保持原冠军。然后在确认实例上比较：每次轮流取 12 个，用 Wilcoxon 单侧检验，p < 0.05 才算胜出；还要在全部确认实例上零失败。还没有冠军时，在确认实例上失败的挑战者留在种群里，记下它的确认失败数供 `_fallback` 比较；第一个冠军出现后，这些成员移出种群。没有确认集的题（spec 没配 `generated`）只看重测：第一个通过重测的程序直接当冠军，之后比两次的平均搜索分 | `_challenge`、`verdict` | `new_champion`、`kept_champion`、`not_better_on_average`、`failed_on_repeat`、`failed_on_confirmation` |
| G3 结构缺陷变成反例 | 冠军在某个实例上比已知最好的解差 0.002 以上，就用 0.2 倍时限重跑一次（`mark_stuck`）。结果不变，说明是程序里的规则排除了更好的解，不是时间不够。这时先让模型对照那个更好的解逐步追踪代码（`diagnosis_prompt`），再让它改（`counterexample_text`，实例和解超过 24000 字符就不展示）。每个缺陷最多试 3 次。更好的解如果是冠军自己（或另一个 run 里同一份代码）找到的，就不是规则排除了它，记为 `search_limited`，不送反例 | `_next_gap`、`_counterexample`、`_closes`；已知最好解记在 `BestKnown` | `structural_gap`、`search_limited`、`gap_closed`、`gap_open` |
| 没有冠军时的选择 | 取搜索集 + 全部确认实例上失败最少的成员，失败数相同时比搜索分 | `_fallback` | `fallback` |

这些参数可以在配置的 `"constraints": {...}` 里改，默认值见 `Constraints`：`repairs` 2、`gap` 0.002、`gap_attempts` 3、`probe_scale` 0.2、`alpha` 0.05、`confirm_block` 12、`max_example_chars` 24000。

#### 4.4 实验记忆：`llm4ad/method/hypoevo/memory.py`

- **账本**：`ExperimentMemory.add()` 把每次尝试都写进 `trials.jsonl`，失败的和无效的也写，内容包括假设、和父代 0 的配对比较（`paired_evidence`）、代码 diff。
- **经验门槛**：在同一个 protocol、同一组实例上，对每个实例的增益减去 0.005，做精确的单侧 Wilcoxon 检验，p < 0.05 才记为 `validated`。FrontierOR 的增益是分数差（`FrontierORTask.relative_gain`），因为分数本来就是和参考值的比值。
- **召回**：`retrieve()` 优先挑和当前父代、当前算子相关的记录，并尽量同时给出一条改进的和一条变差（或无效）的，作为对照，最多 6 条。实例少于 5 个时检验永远通不过，所以 `hypoevo_hard` 下没过门槛的改进也会召回，标成 `validated=false`。
- **总结**：summary 步定期调用 LLM 重写一份总结，最多 4000 字符，要求它只把 `validated=true` 的记录说成改进。

#### 4.5 LLM 接口和预算

- **`.env`**：`run_experiment.py` 的 `load_env()` 读仓库根目录的 `.env`。可以写多组 key，配置里 `"provider": "deepseek"` 时取 `LLM_MODEL` 以 deepseek 开头的那一组。
- **`HttpsApi`**（`llm4ad/tools/llm/llm_api_https.py`）：OpenAI 兼容接口。针对 DeepSeek：路径不加 `/v1`；思考开关用 DeepSeek 自己的字段；记录 `finish_reason`，用来识别被 `max_tokens` 截断的回复。
- **`BudgetedLLM`**（`runtime.py`）：调用次数到 `max_calls` 就结束 run。任何一次 API 错误都会结束 run（重试由 `llm_retries` 控制）。`llm_trace.jsonl` 不记录异常文本，以免把 key 写进日志。
- **配置**里的 `llm`：`temperature` 1.0、`max_tokens` 16384、`timeout` 600、`enable_thinking` false（参考 `config_frontieror_hard.json`）。

#### 4.6 对照基线：EoH 和 PartEvo

`llm4ad/method/eoh/`、`llm4ad/method/partevo/` 用它们自己的默认设置，和 HypoEvo 在相同的调用预算、相同的种子下运行。它们只拿到总分，不经过 G2–G4。`run_experiment.py` 的 `BaselineRecorder` 把它们的候选也写成 `candidates.jsonl`，所以选程序和演化树网页对三种方法的处理方式一样。

### 第 5 级：选定程序，写回 starter

搜索时的分数来自一次评测，而且常常是缩短时限下的结果；anytime 算法的结果还会随机器负载变化。所以交之前要在真实时限下重测。代码在 `frontieror_finalize.py`：

1. **候选**：
   - `candidates()` 收集给定 run 里所有带分数的程序（`candidates.jsonl`、`seeds.json`、`best.py`），去重后按搜索分取前 3 个。
   - 也可以用 `--pick <run 目录>:<候选 id 或 best>` 直接指定一个（`picked()`）。
   - 假 LLM 跑出的 run 会被拒绝。
2. **重测**：`reevaluate()` 在真实时限（`time_scale` 1，绑 2 核）下每个候选跑 2 次，选平均分最高的；平均分相同看最低分。
3. **写回**：
   - `--write` 写入 `frontieror-starter/algorithms/<题目>/solve.py`，内容是程序加上官方 `DATA_LOADER`；文件已存在时要加 `--force`。
   - `--test` 在 starter 里运行 `frontieror test <题目>`。
   - 报告写在 `outputs/frontieror_final/<题目>/`（`report.json`、`chosen.py`），**不写进 `algorithms/`**，因为那里的每个文件都会被提交。

默认的候选按搜索分挑，不看硬约束：可能挑中被 G2 拒绝的程序，也不看谁是冠军（第 3 节的 M2）。所以 `hypoevo_hard` 的 run 请用 `--pick`：

- 一般情况下，选 run 交出的程序（`:best`）。
- hoffman1993 这类经常交不出可行解的题：用第 3 级的 `frontieror_generator_check.py` 换新的随机种子，在留出的生成实例上比较几个程序（`--extra`），**以失败数为主要指标**，选定后再 `--pick`。

### 第 6 级：提交

在 `frontieror-starter/` 里运行 `uv run frontieror submit --wait`。它会上传 `algorithms/` 下**所有题目**当前的程序，并占用全队当天的提交次数，所以提交前先在群里确认。官方只返回每个私有实例的分数或失败原因，看不到目标值和日志。

### 旁路：观察

`GUI/evotree/` 把 run 的 `candidates.jsonl` 和 `gates.jsonl` 画成演化树网页，见第 8 节。

## 3. 针对这个比赛的适配

### 3.1 已经做了的

| 比赛的要求 | 我们的适配 | 代码 |
|---|---|---|
| 交的是完整算法 `solve(instance, time_limit_s) -> dict`，不是 LLM4AD 常见的单个启发式函数 | 进化对象是整个 `solve`。import 和辅助函数都要写在 `solve` 里面，因为 EoH 和 PartEvo 只保留入口函数体；它们从回复里提取 import 时，按题目允许的模块列表处理 | `frontieror_task.py` 的 `TEMPLATE`、`DESCRIPTION`；`run_experiment.run_worker` 设 `SampleTrimmer.hoistable_modules` |
| 在主办方沙盒里运行：2 vCPU、4 GB、不联网、每个实例有时限 | 用比赛的 Python 3.14 环境，在只读目录里运行；`taskset` 绑 2 个独占的核，`OMP_NUM_THREADS=2`；到时限杀掉；内存峰值超过 4096 MB 记为崩溃 | `FrontierORTask.run_instance`、`cpu_slot`、`run`、`tree_rss_mb` |
| 只能用开源依赖，只能用 Python | 允许的模块 = 官方镜像预装包 + 一组标准库，接口检查拒绝其他 import，提示词写明没有 Gurobi、CPLEX | `FrontierORTask.allowed_modules`、`STDLIB_MODULES`、`validate_program` |
| 解要写成 `solution.json`，由官方 `DATA_LOADER` 读写 | 评测时和写回 starter 时，都把官方 `DATA_LOADER` 拼在 `solve` 后面 | `data_loader()`、`frontieror_finalize.py` |
| 官方的失败状态和计分公式 | 相同的状态名、相同的公式（上限 2，失败 0），一道题取实例平均 | `outcome`、`instance_score` |
| 参考值不公开 | 用公开数据集里的 Gurobi 解当本地参考值：只取逐字节相同的实例，用 checker 重算 | `frontieror_round.hf_references` |
| 不允许手写算法，模板只返回空解 | 种子由 LLM 写，带修复循环；三种方法共用同一份种子 | `frontieror_seeds.py` |
| 公开实例只有 1–2 个，tiny 实例人人满分 | 实例生成器、搜索集 + 确认集、生成器验收；不重建私有实例 | 第 3 级 |
| 一个实例失败就是 0 分；公开实例上失败，整道题的私有实例全部 0 分 | `hypoevo_hard` 的 G2–G4；比较“经常失败”的题时以失败数为主 | `constraints.py`、`hypoevo.py` |
| 分数是和参考值的比值，每题实例很少 | 经验门槛的增益改用分数差；带硬约束时，没过门槛的改进也召回 | `FrontierORTask.relative_gain`、`ExperimentMemory.retrieve` |
| 搜索分有噪声 | 交之前在真实时限下重测 | `frontieror_finalize.py` |
| 评测慢（每个实例最长 5 分钟） | 同一程序的实例并行跑（`instance_jobs`）；环境复制到计算节点的本地盘（`stage_local`）；搜索可以缩短时限（`time_scale`）；整个 run 有总时限（`worker_timeout`） | `frontieror_task.py`、`run_experiment.py` |
| 用 DeepSeek | 适配它的请求路径和思考开关，检测被截断的回复，`.env` 支持多组 key | `llm_api_https.py`、`load_env` |
| `algorithms/` 里的每个文件都会被提交 | 报告和中间文件一律写在 `outputs/` 下 | `frontieror_finalize.py` |
| 本地结果要能复现、能比较 | `protocol_id` 把影响分数的一切都哈希进去，只有同一 protocol 的分数才配对比较 | `FrontierORTask.__init__` |

### 3.2 还必须做的

编号沿用组内讨论文档（M1–M19）。状态截至 2026-12-12。

**Stage 1 开始前（2027-01-04）必须解决。** Stage 1 每周一放 15 道新题，一轮 7 天，每天只能提交 1 次；不交的题记 0 分。

- **M1 没有一轮 15 题的自动调度。** 现在第 1–5 级要逐题手动跑。需要一个驱动脚本：按题并行、断点续跑，先保证每道题都有一个可行程序，再做优化。
- **M2 选程序和硬约束不一致。** 第 5 级默认按搜索分挑，可能挑中被 G2 拒绝的程序。现在只能手动 `--pick`，应改成只从冠军和通过 G4 的程序里选。
- **M3 实例生成器只覆盖 4 道练习题。** Stage 1 都是新题，没有生成器的题，G2 只能在 1–2 个公开实例上检查，G4 也没有确认实例。需要让 LLM 写生成器，或者改用公开数据集里的实例（要全队先商量）。
- **M4 没有参考值的题会被排除。** `frontieror_round.py` 会直接跳过这种题，等于 0 分。应改用目前最好的可行解当临时参考值。
- **M5 没有保底程序。** 种子全部失败时，这道题就没有程序可交。需要换更强的模型或增加修复次数，先交一个简单但可行的程序。
- **运行时兜底（harness）写好了，还没有用到提交上。** `frontieror/harness.py` 作为 `solve.py` 运行，进化出的程序改名为 `candidate.py`，由它在子进程里启动。程序崩溃、超时、超内存或者交出不可行解时，改交备用程序 `fallback.py` 的解。
  - 本地试用：在题目的 spec 里加 `"harness": {"fallback": "<备用程序文件>", "validator": "checker"}`，路径相对 `example/experiments/hypoevo/`。不写这一项，评测和以前完全一样。`"checker"` 用的是官方 checker，只能用于本地测量，不能提交。
  - 还缺：用以前失败过的程序测量能救回多少；在官方沙盒里校准时间参数（现在是估计值）；让 `frontieror_finalize.py` 写出这几个文件；把失败信息和调用栈反馈给搜索；向主办方确认允许这样包装。
- **M6 10 秒和 5 分钟两档时限没有适配。** G3 用 0.2 倍时限对比，10 秒的题只剩 2 秒；5 分钟的题评测耗时是现在的 5 倍。要按时限分别设置对比比例、实例数和调用次数。
- **G2 会被谁都解不出的实例卡住**（第 10 节）。打算的改法：在所有已测程序都失败的实例上失败，不再阻止程序进入种群；失败实例完全相同、分数更高的程序也能进入。
- **M7 提交记录。** 练习阶段已经正式提交两次：12-09 总分 0.7807，12-11 总分 0.8095。还缺一个固定流程，记录每次提交的各题程序版本和官方得分。

**会影响成绩，可以边做边改。**

- **M8 反例缺少“更好的解”。** 公开实例只有参考目标值，没有可以给模型看的解。精确模型（`--exact`）的入口已经有了，但还没用真实 LLM 跑过。
- **M9 少见的失败拦不住。** 应增加确认实例，并把出现过失败的实例永久留在检查集里。
- **M10 有的 checker 只认原始实例文件。** 这种题无法检验生成的实例，应关掉生成实例，只用公开实例。
- **M11 没有用上额外的开源包。** 官方允许最多加 50 个 PyPI 包，我们只开放了预装的那些。
- **M12 只允许一个 `solve` 函数。** 这是为了兼容 EoH 和 PartEvo；官方允许多个文件。
- **M13 搜索反馈里没有求解过程。** 应记录程序在什么时候找到最好解，写进提示词。
- **M14 假设机制还没起过作用。** 实例太少，检验通不过。有了生成实例之后要重新检查，仍然无效就关掉，省下调用次数。
- **M15 候选之间不能并行。** 同一程序的各个实例已经并行，但程序之间还是串行。
- **M16 本地环境和官方镜像有差别。** 我们用 Python 3.14 跑，官方用 3.12，还没有用官方镜像对照过。
- **M17 没有利用“同分比用时”。** 已经证明最优时，应该提前结束。

**Stage 2 之前。**

- **M18 Stage 2 不公开 checker。** G2–G4 和本地打分都依赖 checker。需要让 LLM 根据题面写 checker，并用有官方 checker 的题衡量它的准确率。
- **M19 要提交工作流源码。** 现在的入口分散，还依赖我们的集群环境。要包装成官方的 `find_algorithm` 入口，整理依赖和说明。

## 4. 第一次配置

在仓库根目录执行：

```bash
# 1. 我们自己的 Python 环境（3.11）
python3.11 -m venv .venv-hypoevo
.venv-hypoevo/bin/pip install -r example/experiments/hypoevo/requirements.txt

# 2. 官方 starter：clone 后登录并下载题目（要有比赛账号，会打开浏览器登录；需要先装 uv）
git clone https://github.com/Alpha-Z-Pte-Ltd/frontieror-challenge-starter.git frontieror-starter
cd frontieror-starter && uv run frontieror init && cd ..
```

starter 也可以放在别处，设环境变量 `FRONTIEROR_STARTER=<路径>` 即可。我们的 `solve.py` 和 checker 在 starter 的 3.14 环境里运行，搜索本身用 3.11 环境。

**LLM 的 key** 放在仓库根目录的 `.env` 里。这个文件已被 `.gitignore` 忽略，**不要提交**：

```bash
LLM_MODEL="deepseek-..."
LLM_API_KEY="sk-..."
LLM_BASE_URL="https://api.deepseek.com"
```

可以写多组，组与组之间空一行，第一组是默认。先发一次很短的真实请求，检查 key 和模型能不能用：

```bash
cd example/experiments/hypoevo
../../../.venv-hypoevo/bin/python check_llm.py --config config_frontieror_hard.json
```

## 5. 跑测试

测试都用假 LLM，不花钱、不联网。在 `example/experiments/hypoevo/` 下运行：

```bash
PYTHONHASHSEED=0 ../../../.venv-hypoevo/bin/python -m pytest -q test_*.py
```

结果应该是 **179 passed**，约 5 分钟（2026-12-15 实测）。`test_frontieror.py` 需要初始化过的 starter，没有时这部分会跳过（skipped），通过数相应变少。

| 文件 | 测的是什么 |
|---|---|
| `test_hypoevo.py` | HypoEvo 的搜索循环：配对比较、实验记忆、经验门槛 |
| `test_constraints.py` | 硬约束 G2–G4，以及没有冠军时怎么选程序 |
| `test_explore.py` | 按行为去重、探索步的触发规则 |
| `test_llm_provider.py` | `.env` 解析、DeepSeek 请求格式、回复被截断时的处理 |
| `test_tasks.py` | 把任意 LLM4AD 任务接进实验框架（`tasks.py`） |
| `test_partevo.py`、`test_tsp_eohs.py` | PartEvo 的生态位、TSP 任务的计分 |
| `test_frontieror.py` | 比赛任务：计分公式、checker、失败记 0 分、接口检查、绑核和内存上限、种子的修复循环、写回 starter |
| `test_frontieror_harness.py` | 运行时兜底：故意制造卡死、异常、爆内存、不可行解等故障，检查 harness 按时交出正确的解 |
| `test_harness_interface.py` | EoH/PartEvo 重建程序时保留用到的顶层 import、CVRP 模板的容量注解、允许模块的列表对每种方法都一样 |
| `test_mec.py` | MEC 评测器（生态位实验用的任务）：评测次数上限、越界查询、失败分类 |

在集群上，测试和下面的冒烟运行都要放到计算节点上跑（例如 `srun ... bash -c '...'`），不要在登录节点上跑。

**冒烟运行**：用假 LLM 把整条链路走一遍，约 2 分钟。时限缩到 1/10，只能说明链路通了，不能说明搜索效果。

```bash
../../../.venv-hypoevo/bin/python run_experiment.py --smoke --config config_frontieror_round.json \
    --tasks fischetti1998 --methods hypoevo eoh --output-dir outputs/smoke
../../../.venv-hypoevo/bin/python frontieror_seeds.py --config config_frontieror_round.json \
    --task fischetti1998 --smoke --output-dir outputs/smoke_seeds
```

## 6. 跑完整流程的命令

以下命令都在 `example/experiments/hypoevo/` 下执行，`PY=../../../.venv-hypoevo/bin/python`。

```bash
# 第 1 级：参考值和配置
$PY frontieror_round.py --fetch-hf

# 第 2 级：种子（每个文件最多 16 次调用），然后把种子写进配置
$PY frontieror_seeds.py --config config_frontieror_round.json --task fischetti1998 --seeds 2024 --run
$PY frontieror_round.py

# 第 3 级（只对有生成器的题）：生成实例；换了生成器要先验收
$PY frontieror_prepare.py --task hoffman1993 --seed 2027
$PY frontieror_generator_check.py --task hoffman1993 --seeds 3003 3004 --pool 100 --count 60
#   然后在配置里给这道题的 spec 加 "generated": "outputs/frontieror_generated/hoffman1993_2027"，
#   方法用 hypoevo_hard（参考 config_frontieror_hard.json）

# 第 4 级：搜索
$PY run_experiment.py --run --config config_frontieror_round.json --tasks fischetti1998 \
    --methods hypoevo_hard eoh partevo --seeds 2024 --output-dir outputs/round1 --jobs 3

# 第 5 级：选定、写回、官方 test
$PY frontieror_finalize.py --config config_frontieror_round.json --task fischetti1998 \
    --pick outputs/round1/fischetti1998/hypoevo_hard/2024:best --write --force --test

# 第 6 级：提交（先和全队确认）
cd ../../../frontieror-starter && uv run frontieror submit --wait
```

- **`--config` 每次都要写**：`frontieror_seeds.py` 和 `frontieror_finalize.py` 不带 `--config` 时读的是 `config_frontieror.json`（练习初期的配置），不是 `config_frontieror_round.json`。照上面的命令跑没有问题。
- **花费**：`--max-calls` 是每个 run 的 LLM 调用上限（配置里一般是 50 或 150）。
- **算力**：每次评测绑 2 个核，同一个程序的各个实例同时跑，所以占用的核数约为 `--jobs` × 实例数 × 2。在真实时限下，每个候选的评测约需 1 分钟，一个 50 次调用的 run 约 1 小时。
- **中断续跑**：run 中断后重新运行同一条命令，已完成的 run 会跳过。

## 7. 每个 run 的输出

`outputs/<目录>/<题目>/<方法>/<seed>/` 下：

| 文件 | 内容 |
|---|---|
| `best.py` | 这个 run 最后交出的程序 |
| `result.json` | 状态、调用次数、token 用量、搜索分 |
| `candidates.jsonl` | 每个候选：代码、父代、算子、每个实例的结果 |
| `gates.jsonl` | 硬约束的每次判定（只有 `hypoevo_hard` 才有） |
| `trials.jsonl` | 实验记忆的账本：假设、配对比较、代码 diff |
| `population.jsonl` | 每一步之后的种群 |
| `state.json` | 结束时的种群、冠军、已知最好解 |
| `llm_trace.jsonl` | 每次 LLM 请求和回复 |
| `console.log` | 运行日志 |

`outputs/` 被 `.gitignore` 忽略，不要提交。

## 8. 演化树网页

`GUI/evotree/evotree.py` 把一个或多个 run 画成演化树：每个节点是一个候选程序，边连向它的父代。它只用标准库，不用安装别的东西。在仓库根目录运行：

```bash
# 生成一个独立的 HTML 文件，下载到本地用浏览器打开
.venv-hypoevo/bin/python GUI/evotree/evotree.py build \
    example/experiments/hypoevo/outputs/round1/fischetti1998 -o evotree.html

# 或者开一个会自动刷新的网页，边跑边看
.venv-hypoevo/bin/python GUI/evotree/evotree.py serve \
    example/experiments/hypoevo/outputs/round1 --port 8765
```

- 网页从 cdnjs 加载 D3 画图库，所以打开时浏览器要能联网。
- 参数可以是单个 run 目录，也可以是它上面任意一层目录，会自动找出下面所有的 run。名字以 `_` 开头的目录会跳过。
- `serve` 只监听 127.0.0.1。在集群上要先做端口转发：`ssh -L 8765:localhost:8765 <登录节点>`，然后在自己的电脑上打开 http://localhost:8765。
- 网页里可以：
  - 切换 run；在“演化树”和“列表”之间切换；
  - 按得分、生态位或算子给节点着色；“定位最优”；
  - 看“目前最优随 LLM 调用次数的变化”；
  - 点开节点看完整代码，或看它相对父代改了什么，并复制代码。
- **FrontierOR 的 run 还能看失败情况**：
  - 着色选“失败数”：绿色表示所有实例都没失败，从黄到红表示失败越来越多。
  - 节点卡片列出失败的实例和原因，以及硬约束的判定。
  - 列表视图有“失败”和“判定”两列。
  - 顶部汇总显示零失败程序的个数，以及 G2、G4 的统计。
  - 带硬约束时，最后交出的程序（`best.py`）不一定是分数最高的，网页上会标出“最终交出（best.py）”。
- 也能读 LLM4AD 自带 profiler 写的 `samples/samples_*.json`。旧的 EoH/PartEvo run 没有记录父代时，会根据生成提示词引用了哪些旧程序来推断父代，网页上会注明。
- LLM4AD 的桌面 GUI（`python GUI/run_gui.py`）里有一个 “Evolution tree” 标签页，可以边跑边看同样的树；点 “Open in browser” 会打开上面的网页。

## 9. 注意事项

- **不要手改 `algorithms/` 里的程序**，也不要往里放别的文件：这个目录里的每个文件都会被提交。
- **不要提交**：`.env`（key）、`outputs/`（运行结果）、`seeds/*.json`（种子程序，里面有我们提交过的算法）、`frontieror-starter/`。
- **私有实例不能提取、重建或传播。** 公开数据集（Hugging Face）里的大实例，只能在全队商量后用来检查生成器、测试已经选定的程序，**不能用于搜索和挑选程序**。练习阶段的私有实例就是数据集里的同名文件，拿它们搜索等于在计分实例上训练。
- **真实运行要花钱**（DeepSeek 的 token），也要占计算资源。先用 `--smoke` 和测试确认链路没问题。
- **本地评测要和沙盒条件一致**：每次评测绑 2 个核，内存峰值超过 4096 MB 记为崩溃。

## 10. 已知问题

- **G2 会被谁都解不出的实例卡住。** 2026-12-11 在 hoffman1993 上，有一个搜索实例在 60 s 内没有任何程序能解出（参考求解器也要将近 600 s）。G2 因此把所有新程序都挡在门外，种群里一直只有 1 个替补，冠军挑战一次也没发生。另外，有个候选和替补失败的实例完全相同、分数更高，也被拒绝了。改法见 3.2，**还没有改。**
- 只有 4 道题有生成器，只有 hoffman1993 有参考求解器。其他题的 G2 只能在公开实例上检查，G4 没有确认实例，只看重测（见 4.3）。
- 生成实例的规模和结构是根据题面猜的，和私有实例像不像，无法直接验证，只能看官方提交的结果。例如 hoffman1993 换成在生成实例上失败更少的程序后，私有实例上的失败从 2 个降到了 1 个。
- 代码注释里引用的 `docs/frontieror/README.md §…` 是我们的实验记录，不在公开分支里。
