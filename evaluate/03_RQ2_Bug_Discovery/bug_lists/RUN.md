# RUN.md — Bug 清单（逐条明细）

## 用途
输出四库逐条 bug 清单（semanticfuzz_pytorch_bug_list.xlsx / tensorflow_bug_list.xlsx），含 Issue 链接、
影响版本、缺陷类别、触发语义描述；`minimized_examples_stats.json` 为最小化示例统计。

## 运行命令
```bash
python3 analyze_bugs.py            # 汇总 bug 统计
# 生成 Excel 清单（依赖联网抓取 issue 元数据）：
python3 analyze_bugs.py --export-xlsx
```

## 输入/输出
- 输入：`API_bug_*.txt`（各库 bug API 集合）
- 输出：`*_bug_list.xlsx`、`minimized_examples_stats.json`

## 复现对应
论文 RQ2 的 bug 明细表与缺陷类别（Segfault / Memory-related / Incorrect result / Runtime error 等）。
