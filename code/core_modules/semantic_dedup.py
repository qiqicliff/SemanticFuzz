"""
语义骨架 / 去重工具（SF 语义机制去重层）：

    ast_key(code)    规范化 AST 键（保留常量值、去掉位置信息）；不可解析返回 None

用途：
  - generate.py：种子生成去重 + 多样性再生
  - mutation_utils.py：变异变体去重（调用内）

同构代码 = 相同调用结构 + 相同常量取值 → 相同键；任一节（含常量）不同 → 异键。
不可解析代码返回 None（调用方按唯一处理，保守不参与去重）。
"""
import ast
import re

_POS = re.compile(r" line=\d+| end_line=\d+| end_col_offset=\d+| col_offset=\d+")


def ast_key(code: str):
    """返回规范化 AST 键；code 为空或不可解析时返回 None。"""
    if not code:
        return None
    try:
        tree = ast.parse(code)
        return _POS.sub("", ast.dump(tree))
    except Exception:
        return None
