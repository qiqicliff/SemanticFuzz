"""语义单元消融开关（论文 RQ3 语义单元消融协议）。

env SF_ABLATE 指定从生成输入中省略的语义单元（逗号分隔）：
    f  = functionality（功能交互，S_f）
    c  = syntax_constraint（语法约束，S_c）
    p  = param（参数类型/取值，S_p）
    e  = example（示例，S_e）

作用点（只在 LLM 输入侧屏蔽，不改变组合枚举结构，保证各变体
生成相同数量的测试程序）：
    partition._semantic_info  —— init_code 生成上下文（c/p）
    generate.gen_prompt        —— 参数类型 / 功能交互 / 语法约束 三行（p/f/c）
    sf_worker stage_mutate     —— func2 的 S_f 场景接地（f）

注：当前流水线中 example 仅用于组合计数（recombine.cardinalities 的
V_e），不进入任何生成 prompt；因此 SF_ABLATE=e 在结构上等价于 SF，
作为对照变体运行并如实报告。

默认（未设置 / 空）= 完全关闭，流水线行为与未改动时逐字节一致。
"""

import os

_ALIASES = {
    "f": "f", "s_f": "f", "sf": "f", "functionality": "f",
    "c": "c", "s_c": "c", "sc": "c", "constraint": "c",
    "syntax_constraint": "c",
    "p": "p", "s_p": "p", "sp": "p", "param": "p",
    "e": "e", "s_e": "e", "se": "e", "example": "e",
}


def ablate_units():
    """返回当前进程应省略的语义单元集合（frozenset，可为空）。"""
    raw = os.environ.get("SF_ABLATE", "")
    out = frozenset()
    for tok in raw.replace(";", ",").split(","):
        key = _ALIASES.get(tok.strip().lower())
        if key:
            out = out | frozenset([key])
    return out
