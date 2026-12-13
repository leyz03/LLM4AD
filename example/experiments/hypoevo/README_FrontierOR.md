# FrontierOR Challenge 工作流：组员上手指南

这个分支是我们参加 FrontierOR Challenge（Main 赛道）用的 LLM 工作流。每道运筹优化题，都由 LLM 自动写出求解程序 `solve.py`，再用进化搜索改进它。框架基于 LLM4AD：搜索方法是我们自己写的 HypoEvo（带硬约束），EoH 和 PartEvo 是对照基线。

比赛规则里最要紧的两条：

- **交上去的算法必须由工作流生成，不能手改。** 想改进结果，只能改工作流（提示词、搜索、评估），不能改 `algorithms/` 里的程序。
- **Stage 2 的 Main 赛道要提交工作流源码**，也就是这个分支里的代码。所以这里的代码要能让别人照着跑起来。

下面依次介绍：代码在哪、第一次怎么配置、怎么跑测试、怎么跑完整流程、怎么用生成实例和硬约束、怎么看进化路径的网页，以及注意事项。所有命令都在 Linux 集群（Savio）上验证过。

---

## 1. 代码在哪

| 内容 | 位置 |
|---|---|
| HypoEvo 搜索方法 | `llm4ad/method/hypoevo/`（硬约束在 `constraints.py`，探索步在 `explore.py`） |
| EoH、PartEvo（对照基线） | `llm4ad/method/eoh/`、`llm4ad/method/partevo/` |
| LLM 接口（含 DeepSeek） | `llm4ad/tools/llm/llm_api_https.py` |
| 实验入口 | `example/experiments/hypoevo/run_experiment.py` |
| 比赛任务：运行 `solve.py`、调 checker、算分 | `example/experiments/hypoevo/frontieror_task.py` |
| 准备一轮题目：参考值和配置 | `frontieror_round.py` |
| 让 LLM 写种子程序 | `frontieror_seeds.py` |
| 实例生成器（4 道题） | `frontieror_generators.py` |
| 准备生成实例（搜索集和确认集） | `frontieror_prepare.py` |
| 生成器验收（不调用 LLM） | `frontieror_generator_check.py` |
| 选出程序，写回 starter 并测试 | `frontieror_finalize.py` |
| 按实例规模统计失败数和分数 | `frontieror_size_report.py` |
| 公开实例的参考值、参考求解器 | `frontieror/references/`、`frontieror/reference_solvers/` |
| 配置示例 | `config_frontieror.json`（1 道题）、`config_frontieror_round.json`（6 道练习题）、`config_frontieror_hard.json`（硬约束） |
| 测试 | `test_*.py`（见第 3 节） |
| 进化路径可视化 | `GUI/evotree/`（见第 7 节） |
| 官方 starter | `frontieror-starter/`，要自己 clone，**不在本仓库里** |

除特别说明外，`example/experiments/hypoevo/` 下的文件都在这个目录里运行。

## 2. 第一次配置

在仓库根目录执行：

```bash
# 1. 我们自己的 Python 环境（3.11）
python3.11 -m venv .venv-hypoevo
.venv-hypoevo/bin/pip install -r example/experiments/hypoevo/requirements.txt

# 2. 官方 starter：clone 后登录并下载题目（要有比赛账号，会打开浏览器登录；需要先装 uv）
git clone https://github.com/Alpha-Z-Pte-Ltd/frontieror-challenge-starter.git frontieror-starter
cd frontieror-starter && uv run frontieror init && cd ..
```

`frontieror init` 会下载题面、实例格式、公开实例和 checker，放在 `frontieror-starter/data/problems/<题目>/`，并在 `frontieror-starter/.envs/` 里建好比赛用的 Python 3.14 环境。我们的 `solve.py` 和 checker 都在这个 3.14 环境里运行，搜索本身用 3.11 环境。starter 放在别处也可以，设环境变量 `FRONTIEROR_STARTER=<路径>` 即可。

**LLM 的 key** 放在仓库根目录的 `.env` 里（已被 `.gitignore` 忽略，**不要提交**）：

```bash
LLM_MODEL="deepseek-..."
LLM_API_KEY="sk-..."
LLM_BASE_URL="https://api.deepseek.com"
```

可以写多组，组与组之间空一行，第一组是默认。配置里写了 `"provider": "deepseek"` 时，用 `LLM_MODEL` 以 `deepseek` 开头的那一组。先用一次很短的真实请求检查 key 和模型能不能用：

```bash
cd example/experiments/hypoevo
../../../.venv-hypoevo/bin/python check_llm.py --config config_frontieror_hard.json
```

## 3. 跑测试

测试都用假 LLM，不花钱、不联网。在 `example/experiments/hypoevo/` 下：

```bash
PYTHONHASHSEED=0 ../../../.venv-hypoevo/bin/python -m pytest -q \
    test_hypoevo.py test_constraints.py test_explore.py test_llm_provider.py \
    test_tasks.py test_partevo.py test_tsp_eohs.py test_frontieror.py test_sizes.py
```

应该是 **149 passed**，约 5 分钟。`test_frontieror.py` 要用到初始化过的 starter，没有 starter 时会跳过（skipped）。

| 文件 | 测的是什么 |
|---|---|
| `test_hypoevo.py` | HypoEvo 的搜索循环：成对比较、证据记忆、经验门槛（Wilcoxon 检验） |
| `test_constraints.py` | 硬约束 G2–G4（见第 6 节），以及搜索结束时还没有冠军时怎么选程序 |
| `test_explore.py` | 按行为去重、探索步的触发规则 |
| `test_llm_provider.py` | `.env` 解析、DeepSeek 请求格式、回复被截断时的处理 |
| `test_tasks.py` | 把任意 LLM4AD 任务接进实验框架（`tasks.py`） |
| `test_partevo.py`、`test_tsp_eohs.py` | PartEvo 生态位、TSP 任务的计分 |
| `test_sizes.py` | 实例规模：大小分类、按规模加权的搜索分、提示词里的实例表、按规模统计失败（用一个假 starter，不需要真实 starter） |
| `test_frontieror.py` | 比赛任务：计分公式、checker、失败记 0 分、程序接口检查、绑核与内存上限、种子生成的修复循环、写回 starter |

在集群上，测试和下面的冒烟运行都请放到计算节点上跑（例如 `srun ... bash -c '...'`），不要在登录节点上跑。

**冒烟运行**：用假 LLM 把整条链路走一遍，约 2 分钟。时限缩到 1/10，只说明链路通了，不说明搜索效果。

```bash
../../../.venv-hypoevo/bin/python run_experiment.py --smoke --config config_frontieror_round.json \
    --tasks fischetti1998 --methods hypoevo eoh --output-dir outputs/smoke
../../../.venv-hypoevo/bin/python frontieror_seeds.py --config config_frontieror_round.json \
    --task fischetti1998 --smoke --output-dir outputs/smoke_seeds
```

## 4. 完整流程（真实 LLM）

```
frontieror init（官方）──► 题面、公开实例、checker
        │
        ▼
① frontieror_round.py --fetch-hf  → 公开实例的参考值、6 道题的配置
② frontieror_seeds.py --run       → LLM 写的种子程序 seeds/frontieror_<题目>_<seed>.json
③ frontieror_round.py             → 把种子写进配置
④ run_experiment.py --run         → 搜索：outputs/<目录>/<题目>/<方法>/<seed>/
⑤ frontieror_finalize.py          → 选程序，写进 frontieror-starter/algorithms/<题目>/solve.py，再跑官方 test
        │
        ▼
frontieror submit（官方，先和全队确认）
```

对应的命令（在 `example/experiments/hypoevo/` 下，`PY=../../../.venv-hypoevo/bin/python`）：

```bash
$PY frontieror_round.py --fetch-hf
$PY frontieror_seeds.py --config config_frontieror_round.json --task fischetti1998 --seeds 2024 --run
$PY frontieror_round.py
$PY run_experiment.py --run --config config_frontieror_round.json --tasks fischetti1998 \
    --methods hypoevo eoh partevo --seeds 2024 --output-dir outputs/round1 --jobs 3
$PY frontieror_finalize.py --config config_frontieror_round.json --task fischetti1998 \
    --runs 'outputs/round1/fischetti1998/*/*' --write --test
```

说明：

- **① 参考值。** 本地分数 = 参考值和我们目标值的比值（最小化题是参考值 / 目标值，最大化题反过来，上限 2；失败记 0），和官方计分一样。参考值取自公开数据集（Hugging Face 上的 `frontieror/FrontierOR`）里的 Gurobi 解：只取和本地文件逐字节相同的实例，并用该题的 checker 重算。
- **② 种子。** 题目模板本身只返回空解（0 分），所以初始程序也要由 LLM 写。每个名额先写一版，失败就把每个实例的结果发回去修，最多修 3 次；后面的名额要求换一种思路。每个文件默认 4 个种子，最多 16 次调用。**种子文件不在仓库里**，每个人要自己生成。
- **④ 搜索。** 一个（题目, 方法, seed）组合是一个 run。`--max-calls` 是每个 run 的 LLM 调用上限（配置里默认 50 或 150）。每次评估绑 2 个核，同一个程序的各个实例同时跑，所以占用的核数约为 `--jobs` × 实例数 × 2。真实时限下每个候选约 1 分钟，50 次调用的 run 约 1 小时。run 中断后再跑同一条命令，已完成的 run 会跳过。
- **⑤ 选程序。** 默认取搜索分最高的 3 个程序，在真实时限下各重测 2 次，选均值最高的。如果已经用别的办法（例如第 6 节的留出测试）定好了程序，用 `--pick <run 目录>:<候选 id 或 best>` 直接指定。`solve.py` 已存在时要加 `--force`。报告写在 `outputs/frontieror_final/<题目>/`，不会写进 `algorithms/`。
- **提交**：在 `frontieror-starter/` 里运行 `uv run frontieror submit --wait`。它会上传 `algorithms/` 下**所有题目**的当前程序，并占用全队当天的提交次数，提交前先在群里确认。官方只返回每个实例的分数或失败信息。

## 5. 每个 run 的输出

`outputs/<目录>/<题目>/<方法>/<seed>/` 下：

| 文件 | 内容 |
|---|---|
| `best.py` | 这个 run 最后交出的程序 |
| `result.json` | 状态、调用次数、token 用量、搜索分 |
| `candidates.jsonl` | 每个候选：代码、父代、算子、各实例的结果 |
| `gates.jsonl` | 硬约束的每次判定（只有 `hypoevo_hard`） |
| `population.jsonl` | 每步之后的种群 |
| `llm_trace.jsonl` | 每次 LLM 请求和回复 |
| `console.log` | 运行日志 |

`outputs/` 被 `.gitignore` 忽略，不要提交。

## 6. 生成实例和硬约束（`hypoevo_hard`）

公开实例很少：有的题只公开了一个 tiny 实例，所有种子在它上面都是满分，搜索得不到信号。所以我们为 4 道题写了实例生成器（`fischetti1998`、`cordeau2006`、`hoffman1993`、`barnhart2000`），让搜索看到更多规模和结构的实例。生成器只用题面和公开实例的格式，用我们自己的随机种子，不去重建或猜测主办方的私有实例。

`hypoevo_hard` 是带硬约束的 HypoEvo，约束写在代码里，不靠提示词：

- **G2 不失败才能进种群。** 在任何一个搜索实例上失败（没有可行解、崩溃、超时）的程序不进种群，带着 checker 的报错退回给模型修复，最多 2 次。如果所有程序都失败，只留失败最少的一个作替补。
- **G3 结构缺陷变成反例。** 时限变化时结果不变、又比已知可行解差，说明程序里有规则排除了更好的解。这时把更好的解作为反例给模型看。
- **G4 冠军要经过确认。** 新冠军要重测两次，并在搜索时没用过的确认实例上胜过旧冠军，而且一个失败都不能有。一次运气好的分数当不了冠军。

**用法：**

```bash
# a. 生成实例：默认 10 个搜索实例 + 24 个确认实例 → outputs/frontieror_generated/<题目>_<seed>
#    需要这道题的种子文件 seeds/frontieror_<题目>_2024.json。
#    有参考求解器的题（目前只有 hoffman1993）会丢掉求解器 600 s 内解不出的实例。
$PY frontieror_prepare.py --task hoffman1993 --seed 2027

# b. 在配置里给这道题的 spec 加一行 "generated": "outputs/frontieror_generated/hoffman1993_2027"，
#    方法用 hypoevo_hard（参考 config_frontieror_hard.json），然后照常运行：
$PY run_experiment.py --run --config <你的配置> --output-dir outputs/hard1

# c. 换了生成器，搜索之前先验收（不调用 LLM，约 1.5 小时）：可复现、实例合法、像公开实例、
#    两批独立实例对同一组程序的比较结论一致。--extra 把某次 run 的程序加进被比较的程序组。
$PY frontieror_generator_check.py --task hoffman1993 --seeds 3003 3004 --pool 100 --count 60 \
    --runs outputs --extra hard1/hoffman1993/hypoevo_hard/2024:best

# d. 在新的留出实例上比较程序（同一个脚本，换种子），选定后写回：
$PY frontieror_finalize.py --config <你的配置> --task hoffman1993 \
    --pick outputs/hard1/hoffman1993/hypoevo_hard/2024:best --write --force --test
```

比较 hoffman1993 这类“经常交不出可行解”的题时，以**失败数**为主要指标，因为官方计分中失败直接记 0 分。

## 6b. 按实例规模分派（2026-12-13）

仍然只交一个 `solve.py`，由程序自己按规模分派；不拆成按规模分组的几条独立演化。原因：LLM 调用要分给几组，每组实例太少（少于 5 个时 Wilcoxon 检验通不过），合并后还要再验证；组边界只能猜，手写阈值也可能不算“由工作流产出”。

- **每个实例都有规模标签。** 公开实例里名字以 `tiny` 开头的算 small，其余算 large；生成实例沿用生成器的 `kind`（每 4 个里有 1 个 small）。spec 里的 `"sizes": {"实例名": "small"}` 可以覆盖。每个实例还会从 JSON 里提取规模字段（`n`、`num_*`、`number_of_*`），例如 `num_rows=60, num_cols=180`。
- **搜索分以大实例为主。** 默认 `"size_weights": {"small": 0, "large": 1}`：小实例不计分，但小实例失败仍然是失败，G2 照样拒绝，`frontieror_finalize.py` 选程序时也把失败数放在第一位。如果评测的实例全是小的，就退回普通平均。权重写进了 `protocol_id`，新旧分数不会被混在一起比较。
- **提示词里有每个实例的规模。** 任务描述末尾列出搜索实例（规模类别、规模字段、时限），并要求按规模分派：小实例精确求解、证明最优就提前返回；大实例先用构造启发式得到可行解，再用局部搜索或 LNS 改进；大实例上的精确部分（子问题 MIP、CP-SAT）要单独设时间上限，并以启发式解兜底；阈值要根据规模字段选，不能根据实例名。HypoEvo 的结果概况和修复请求里，每个实例后面也会标出 `(large: n=200)` 这样的规模。
- **回到旧行为：** `"size_weights": null, "size_prompt": false`。

**测定效果（A/B）。** `config_frontieror_size_ab.json` 里，hoffman1993 和 fischetti1998 各有两组：`<题目>_size`（新规则）和 `<题目>_nosize`（旧规则）。两组用同一份种子文件、同样的生成实例和预算，只有计分和提示词不同。

```bash
# 1. 两组搜索（需要先有种子文件和生成实例，见第 4、6 节）
$PY run_experiment.py --run --config config_frontieror_size_ab.json --output-dir outputs/size_ab --jobs 4
# 2. 把四个 run 的 best 放进同一个面板，在两批全新的生成实例上测（不调 LLM）
$PY frontieror_generator_check.py --task hoffman1993 --seeds 3005 3006 --pool 100 --count 60 --runs outputs \
    --extra size_ab/hoffman1993_size/hypoevo_hard/2024:best size_ab/hoffman1993_size/hypoevo_hard/2025:best \
            size_ab/hoffman1993_nosize/hypoevo_hard/2024:best size_ab/hoffman1993_nosize/hypoevo_hard/2025:best
# 3. 按规模数失败
$PY frontieror_size_report.py --check outputs/frontieror_generator_check/hoffman1993/report.json
```

面板里两组程序分别叫 `size/<seed>#<id>` 和 `nosize/<seed>#<id>`。主要看**大实例上的失败数**，其次看大实例的平均分。fischetti1998 同样操作；它没有参考求解器，`frontieror_generator_check.py` 会保留全部生成实例，C4 不检查。种子 2024、2025 各跑一次只够看方向；要下结论需要更多种子。

## 7. 进化路径可视化（演化树网页）

`GUI/evotree/evotree.py` 把一个或多个 run 画成演化树：每个节点是一个候选程序，边连向它的父代。只用标准库，不用装东西。在仓库根目录：

```bash
# 生成一个独立的 HTML 文件，下载到本地用浏览器打开
.venv-hypoevo/bin/python GUI/evotree/evotree.py build \
    example/experiments/hypoevo/outputs/round1/fischetti1998 -o evotree.html

# 或者开一个会自动刷新的网页，边跑边看
.venv-hypoevo/bin/python GUI/evotree/evotree.py serve \
    example/experiments/hypoevo/outputs/round1 --port 8765
```

- 网页从 cdnjs 加载 D3 画图库，所以打开时浏览器要能联网。
- 参数可以是单个 run 目录，也可以是它上面的任何一层目录，会自动找出下面所有 run（名字以 `_` 开头的目录会跳过）。
- `serve` 只监听 127.0.0.1。在集群上要先做端口转发：`ssh -L 8765:localhost:8765 <登录节点>`，然后在自己电脑上打开 http://localhost:8765。
- 网页里可以：切换 run；在“演化树”和“列表”之间切换；按得分、生态位或算子给节点着色；“定位最优”；看“目前最优随 LLM 调用次数的变化”；点开节点看代码全文，或看它相对父代改了什么，并复制代码。
- 读两种日志：`run_experiment.py` 的 `candidates.jsonl`，以及 LLM4AD 自带 profiler 写的 `samples/samples_*.json`（GUI 跑出的结果）。旧的 EoH/PartEvo run 没有记录父代时，会从生成提示词里引用了哪些旧程序来推断父代，网页上会注明。
- LLM4AD 的桌面 GUI（`python GUI/run_gui.py`）里也有一个 “Evolution tree” 标签页，可以边跑边看同样的树，点 “Open in browser” 会打开上面的网页。

## 8. 注意事项

- **不要手改 `algorithms/` 里的程序**，也不要往里放别的文件：这个目录里的每个文件都会被提交。
- **不要提交**：`.env`（key）、`outputs/`（运行结果）、`seeds/*.json`（种子程序，里面有我们提交过的算法）、`frontieror-starter/`。
- **私有实例不能提取、重建或传播。** 公开数据集（Hugging Face）里的大实例只能在全队商量后用来检查生成器、测试已经选定的程序，**不能用于搜索和挑选程序**：练习阶段的私有实例就是数据集里的同名文件，拿它们搜索等于在计分实例上训练。
- **真实运行要花钱**（DeepSeek token），也要占计算资源，先用 `--smoke` 和测试确认链路没问题。
- **Main 赛道的算法在主办方沙盒里运行：2 vCPU、4 GB 内存、不联网，只能用开源依赖和 Python。** 本地评估按同样的条件来：每次评估绑 2 个核，内存峰值超过 4096 MB 记为崩溃。

## 9. 已知问题

- ~~**G2 会被谁都解不出的实例卡住。**~~ **已修复（2026-12-12）。** 2026-12-11 在 hoffman1993 上，一个搜索实例在 60 s 内没有任何程序能解出，G2 把所有新程序都挡在门外。现在的规则：
  - 至少 `unsolved_after`（默认 3）个不同程序在某个实例上失败、且本轮还没有程序解出它时，这个实例算“无人解出”，在它上面失败**不再阻止**程序进入种群（`gates.jsonl` 里记为 `passed_unsolved`）。排名和 `_fallback` 仍然计入失败数。
  - 一旦有程序解出该实例，它立刻重新算作阻止性失败：在它上面失败的成员离开种群（记为 `left`）；如果冠军在它上面失败，不失败的挑战者不论搜索分高低都可以挑战，通过重测和确认后取代冠军（`champion_fails_search`）。
  - 替补阶段，失败实例**完全相同**的程序也能进入种群，作为并列替补，不再只留一个。
  - 修复请求里会说明哪些失败是“无人解出”、不会导致拒绝，让模型先修其他失败。
  - 配置里写 `"constraints": {"unsolved_after": 0}` 可以关掉这条规则，回到原来的行为。
- 只有 4 道题有生成器，只有 hoffman1993 有参考求解器。其他题的 G2 只能在公开实例上检查，G4 没有确认实例。
- 生成实例的规模和结构是根据题面猜的，和私有实例像不像无法直接验证。只能看官方提交的结果：例如 hoffman1993 换成在生成实例上失败更少的程序后，私有实例从 2 个失败降到 1 个。
- 代码注释里引用的 `docs/frontieror/README.md §…` 是我们的实验记录，不在这个分支里。
