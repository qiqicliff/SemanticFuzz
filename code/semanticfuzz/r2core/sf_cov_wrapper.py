#!/usr/bin/env python
"""SF 融合执行 + 覆盖率测量包装器（在目标库环境里运行）。

背景：SF/src/fused_fuzz.py 默认用 ``python -m coverage run`` 包住融合
harness。为了让 SF 与基线（cov2/exp 的"每程序一个进程"）口径一致，这里：

    1. cov.start() 之后才 import 目标框架 —— import 期执行的模块级代码
       计入覆盖率（torch/TF 的 Python 实现主要就是导入期代码，不计会让
       C 算子 API 的覆盖率接近 0）；
    2. 用 runpy 执行 __fused__.py（同一进程内逐 case 执行）；
    3. 逐案 incsave 由 harness 里的 coverage.Coverage.current() 完成。

用法：
    python sf_cov_wrapper.py --lib pytorch --source <pkg> \
        --data-file <cov>/.coverage.sf.<pid> -- <fused.py> <start> <end>
"""

import argparse
import os
import runpy
import sys


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lib", required=True)
    ap.add_argument("--source", required=True)
    ap.add_argument("--data-file", required=True)
    ap.add_argument("script")
    ap.add_argument("args", nargs=argparse.REMAINDER)
    ns = ap.parse_args()

    import warnings
    warnings.filterwarnings("ignore")
    os.environ.setdefault("PYTHONWARNINGS", "ignore")

    # 与 cov2/exp 的同口径：框架首次 import 也在 coverage 内执行
    # （torch/TF 的 Python 实现主要就是模块导入期代码；不计 import 行会
    # 让 C 算子 API 的覆盖率接近于 0）。
    import coverage
    cov = coverage.Coverage(data_file=ns.data_file, source=[ns.source],
                            config_file=False)
    cov.start()
    try:
        if ns.lib == "pytorch":
            import torch  # noqa: F401
        elif ns.lib == "tensorflow":
            import tensorflow as tf  # noqa: F401
            try:
                tf.get_logger().setLevel("ERROR")
            except Exception:
                pass
        elif ns.lib == "oneflow":
            import oneflow  # noqa: F401
    except Exception as e:
        print(f"[sf-cov] 预导入失败: {e}", file=sys.stderr, flush=True)

    sys.argv = [ns.script] + list(ns.args)
    try:
        runpy.run_path(ns.script, run_name="__main__")
    finally:
        try:
            cov.stop()
            cov.save()
        except Exception:
            pass
    return 0


if __name__ == "__main__":
    sys.exit(main())
