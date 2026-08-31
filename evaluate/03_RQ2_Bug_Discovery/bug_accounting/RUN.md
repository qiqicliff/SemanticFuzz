# RUN.md — Bug 数量核算

## 用途
根据已确认/已修复的 Issue 链接核算四库（PT/TF/OF/PD）发现的 bug 数量与状态
（Confirmed / Fixed / Known / Rejected），产出 `result1.xlsx` 与各库 bug API 集合（`API_bug_*.txt`）。

## 运行命令
```bash
# 冒烟（本地 issue 链接统计）：
python3 bug_accounting.py --sample api_list/API.txt --max-apis 10
# 全量核算（联网抓取 GitHub issue 状态）：
python3 bug_accounting.py --all
python3 analyze_bugs.py
```

## 输入/输出
- 输入：各库 API 全量清单与 bug 相关 API（`API.txt` / `API_bug_*.txt`）
- 输出：`result1.xlsx`（逐 bug：链接 / 状态 / 影响版本）、各库去重 bug 集合

## 复现对应
论文 RQ2：PT 44 = 18 Confirmed + 16 Fixed + 9 Known + 1 Rejected；TF 25 = 10+4+10+1；
合计（Four）7;总计 75 = 32 Confirmed + 21 Fixed + 20 Known（含 Four）+ 2 Rejected。
