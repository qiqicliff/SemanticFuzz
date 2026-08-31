# RUN.md — FlashFuzz API 覆盖对比

## 用途
FlashFuzz 工具在 PT 1,271 / TF 786 API 集合上的模糊测试（API 工具，与 RQ1 API 覆盖率口径对齐）。
`API_pt_1271_flashfuzz.txt`、`API_tf_786_flashfuzz.txt` 为对应测试 API 集合。

## 运行命令（FlashFuzz 官方工作流，代码见 `flashfuzz_/`）
```bash
PYTHONPATH=. python run.py --lib pytorch    # 或 tensorflow
# 常用：--api-list API_pt_1271_flashfuzz.txt --generations N --mutations M
```

## 输出
生成的测试程序 / 崩溃集（与 SF、DFuzz 在同一 API 口径上对比覆盖率）。

## 复现对应
论文 RQ1 FlashFuzz 对比（API 集合 1,271/786，见 1.md S2）。
