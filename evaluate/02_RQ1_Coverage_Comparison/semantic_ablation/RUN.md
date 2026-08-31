# RUN.md — 语义增强消融（RQ1.6，833/1,784 API）

## 用途
在 help 消息长度 >1000 的 API 子集（PT 833 / TF 1,784）上，比较：
TitanFuzz / TitanFuzz+S / TitanFuzz+S+R 与 DFuzz / DFuzz+S / DFuzz+S+R 与 SF 的 C++ 覆盖率与有效程序数。
代码：`evaluate/unit/` 全套（step1 help → step5 剪枝 + analyze/report）。

## 运行命令
```bash
PYTHONPATH=. python -m evaluate.unit.run --lib pytorch --limit 30   # 冒烟（30 API）
PYTHONPATH=. python -m evaluate.unit.run --all                        # 全量 833/1,784
PYTHONPATH=. python -m evaluate.unit.report                          # 生成分析与报告
```

## 输出
每变体 PT/TF 覆盖/有效 5 值数组（见 `../1.md` S2 1.6 行；数组见 3.md 实验 1.6）。

## 复现对应
论文 RQ1 Table tab-1.6：SF PT 73,111±842/1,709±39、TF 100,109±491/3,981±27。
