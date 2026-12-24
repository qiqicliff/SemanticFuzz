# al_llm：SF(Qwen80b) vs 更强 LLM 直生 —— 3 轮 × 10 API 消融

日期：2026-12-23（汇总/论文：2026-12-24）  实验目录：`paper/ecoop27/al_llm`
论文源文件与编译 PDF：`commit/al_llm_ablation.tex`、`commit/al_llm_ablation.pdf`

## 最终结果（PyTorch，3 轮，每轮 10 API）

覆盖率统一采用独立重放测量（逐目录 `__fused__.py` 经 `r2core/sf_cov_wrapper.py`
在 torch240 环境执行，union executed lines；分母 = PyTorch 274,742 statements）。

| 方法 | r1 | r2 | r3 | 均值 | token 均值 | 耗时均值(s) |
|---|---|---|---|---|---|---|
| SF (Qwen80b, 功能变异优先) | 31.83% | 31.64% | 34.30% | **32.59%** | **120,800** | **507.5** |
| Direct dsv4 | 19.16% | 18.99% | 20.03% | 19.39% | 533,777 | 2,743.9 |
| Direct GPT-6-sol | 19.33% | 14.08% | 20.02% | 17.81% | 687,174 | 1,235.8 |

- 有效程序数（success+exception）三臂逐轮完全对齐：232 / 269 / 271（合计 772）。
- 逐 API 配对：SF 严格高于 dsv4 为 25/30（2 平 3 小负）、高于 GPT 为 25/30（3 平 2 小负）；
  平局均在共享 import 基线附近（35,737–35,749 行），负差均 < 400 行。
- GLM-5.3-flash：网关 `share-codex.top` 持续 502/503，重试后放弃，未纳入最终对比。
- 注意事项：dsv4 端点未遵循 thinking:disabled，completion token 含思考 token（仅解析 text 代码）；
  GPT 网关 r2/r3 prompt_tokens 虚高（r1 ~18k，r2/r3 ~800k），其 token 总数应视为网关口径上界；
  token 跨厂商不可严格等价。

## 设计

- **API 样本**：复用 ablfull/llm_seedmut 已审计的高质量池（`pool_pytorch.json`，977 个满足
  help 200–12000 字符 + extract 语义完整 + 非毒化/非联网），分层抽样 3 轮 × 10 个
  PyTorch API（互不重复、避开旧实验已测 162 个，seed=20261223）。
- **不可用 API 替换**：对 round2/3 在 torch240 环境预检可导入且 callable，排除
  `torch.mps.*` / `torch.cuda.*` / `torch.distributed.*` / `torch.nn.parallel.*`，
  失败者按确定性候选队列替换为下一个可用 API；记录见 `samples/pytorch/replacements.json`。
  round2 替换 2 个、round3 替换 4 个，最终 30 个 API（附录见论文）。
- **SF 臂（Qwen80b 后端）**：r2 `sf` 完整流水线，LLM 端点固定
  `qwen3-next-80b-a3b-instruct`（192.168.131.35:30001/v1），temperature=0。
  按「功能变异优先，其余参数变异等少量」配置：
  `sf_gen_variants=1`, `sf_param_cap=4`, `sf_func2=1`, `sf_func_max=8`,
  `sf_ctx_mutate=1`, `sf_mirror_mutate=1`, `sf_ast=1`, `sf_ast_whitelist=1`,
  `sf_ast_after_success=1`, `sf_mut_workers=6`, `sf_llm_workers=8`（r1）/`6`（r2/r3）。
  SF token/时间计入完整上游语义阶段。
- **纯 LLM 臂（dsv4 / gpt-6-sol）**：先跑 SF；直接 LLM 腿预填充 SF 的
  `help/extract/partition`，从 `partition.jsonl` 取与 SF 相同的语义模板信息
  （init_code / 参数类型 / 功能交互 / 语法约束），仅加一句生成调用该 API 测试程序的提示词；
  无 SF 的分解重组与边界/功能变异。token/时间仅计生成阶段（复用上游不计，口径偏向 direct 臂）。
  - 程序长度：与 SF 对齐，每 API 中位行数 ±20%；程序数：每 API 有效程序数（success+exception）
    与 SF 相同，不足补生成；每次 4 程序，temperature=0.7，最多补 4 轮。
  - `SF_LLM_TEMPLATE_PROMPT=1`，`SF_LLM_MATCH_VARIANTS=1`，`SF_LLM_KEEP_PROMPTS=1`。
  - 后端：dsv4 = `deepseek-v4-flash-0731 @ http://192.168.131.35:30001/claude/v1/messages`
    (Anthropic 协议，请求 thinking:disabled；端点仍返回 thinking 块，**只取 text 代码**，
    prompt_tokens 含 input + cache_creation + cache_read）；
    gpt-6-sol = `https://coderapi.vip/v1/chat/completions`（OpenAI 协议，reasoning_effort=none）。
    所有后端只解析生成的代码块，忽略任何 reasoning/thinking 内容。
- **覆盖率**：`measure_legs_cov.py` 独立重放；每目录 180s、6 workers；所有目录重放成功。
  同时保留 r2 内联覆盖率作参考（聚合范围不同，系统性偏低，不用于对比）。
- **中间数据**：每臂 `work/r{1,2,3}/<arm>/pytorch/` 保存：`llm_prompts/`（完整提示词）、
  `llm_responses/`（原始回复）、`llm_calls.jsonl`（逐调用 token/耗时）、`llm_abl_model.json`、
  `seeds/`、`mutated_codes_pytorch/`、`fuzz_results/`、`help/extract/partition.jsonl`、
  `events.jsonl`、`result.json`；SF 腿另有 `combos.jsonl`、`decompose.jsonl`、`dir_map.json`。

## 运行

```bash
python3 scripts/select_apis.py --rounds 3 --n 10          # 选 API（3 轮 × 10）
# SF 腿（Qwen80b，功能变异优先/参数变异少量）
python r2.py run --method sf --lib pytorch --work .../al_llm/work --tag r1 \
  --apis-file samples/pytorch/round1.txt --set sf_gen_variants=1 --set sf_param_cap=4 ...
# 不可用 API 预检替换（round2/3）
python3 scripts/replace_unusable.py
# 纯 LLM 臂 + targets + 覆盖率重放（自动等待 SF）
nohup python3 scripts/run_pilot.py > runlogs/pilot.log 2>&1 &      # round1
nohup python3 scripts/run_rounds.py > runlogs/rounds.log 2>&1 &    # round2/3
python3 scripts/collect_pilot.py                                  # round1 汇总
python3 scripts/collect_rounds.py                                 # 3 轮总表
```

## 新增共享代码（向后兼容，快照见 `shared_code/`）

- `r2/r2core/config.py`: METHODS 增加 `al-dsv4` / `al-glm` / `al-gpt`（mode=llm_direct）。
- `r2/r2methods/__init__.py`: DRIVERS 注册。
- `r2/r2methods/sf_worker.py`:
  - `_dsv4_al_chat`（Anthropic 端点 + 只取 text 块 + cache token 计入 prompt_tokens）；
  - `_alglm_chat`（share-codex.top Responses API SSE，reasoning effort none 回退）；
  - `_template_prompt` + `SF_LLM_TEMPLATE_PROMPT=1`（纯 LLM 提示词仅用语义模板信息）；
  - `_gen_api_batch` 保存 llm_prompts、连续失败熔断 `SF_LLM_MAX_FAILS`、长度过滤；
  - `dsv4` / `alglm` 加入后端分派、max_tokens、token 估计。
- `r2/r2core/dataset.py`: `apis_file` 选择去重（数据集 jsonl 有 4 个重复 api_name）。

## 资料索引

- `commit/al_llm_ablation.pdf`：实验论文（实验条件、环境、结果、归因、威胁与附录）。
- `results/rounds_summary.json`、`results/rounds_table.md`：逐轮与均值汇总。
- `results/per_api_coverage.json`：逐 API 覆盖行与配对比对（wins/ties/losses）。
- `results/program_stats.json`：程序行数、exact/AST 骨架唯一性统计。
- `samples/pytorch/`：3 轮 API 清单、targets、replacements。
- `scripts/`：抽样、替换、targets 抽取、编排、覆盖率重放与汇总全部脚本。
