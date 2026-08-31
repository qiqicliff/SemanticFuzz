# RUN.md — Seed 生成消融（全量 + 5 语义单元逐项消融）

## 用途
衡量不同种子来源对覆盖率与 bug 命中的影响，并对 5 语义单元逐项消融：
`oneflow_*_result.json` 系列 = oneflow 全量 / 去掉某单元（no_param / no_func / no_constraint / no_example）的评估；
`seed_ev_all_results.json` = 全量 seed 求值。数据覆盖四库全量 API（`API_*.txt`）与随机 100 采样（`API_*_100.txt`）。

## 运行命令
```bash
export PYTHONPATH=evaluate:.
# 冒烟：
python3 -m evaluate.run_experiments --small      # 20 API × 2 重复
# 全量：
python3 -m evaluate.run_experiments             # -> oneflow_*_result.json 系列
python3 -m evaluate.seed_eval                # -> seed_ev_all_results.json
```

## 输出
`all_results.json`、`oneflow_full_result.json`、`oneflow_no_constraint|no_example|no_func|no_param_result.json`、`seed_ev_all_results.json`、`summary.txt`。

## 复现对应
论文 RQ3 seed 消融（随机 vs 单元驱动；逐单元移除的覆盖/有效 降级幅度）。
