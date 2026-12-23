"""SF 确定性功能上下文变异（fctx）：变异阶段的"功能维度"确定性实现。

与 func_mutator（LLM 自由枚举）互补：本模块不依赖 LLM，用纯文本/AST
变换把种子程序放进 6 种高覆盖收益的功能上下文中，物化到该 API 首个种子
__c0 变异目录（fctx_*.py），由 fused_fuzz 统一执行/统计/续跑（零改动）。

6+4 个上下文（每个 = 1 个正交编辑，互不叠加）：
    fctx_grad   autograd：张量构造 monkeypatch 出 requires_grad 输入 +
                对首个带 grad_fn 的结果张量 autograd.backward
                （覆盖 autograd 引擎 + 算子 grad kernel）
    fctx_comp   torch.compile 包裹整个种子（覆盖 _dynamo + _inductor 入口）
    fctx_infer  torch.inference_mode() 包裹（覆盖 inference mode 分发路径）
    fctx_amp    torch.amp.autocast('cpu', bfloat16) 包裹（覆盖 AMP 路径）
    fctx_f16    torch.set_default_dtype(float16) 前缀（覆盖 dtype 分发）
    fctx_f64    torch.set_default_dtype(double) 前缀（覆盖 dtype 分发）
    fctx_fx     torch.fx.symbolic_trace 符号图化种子函数（覆盖 fx IR 路径）
    fctx_save   BytesIO 张量 save/load 往返前缀（覆盖序列化 C++ 路径）
    fctx_view   种子产物张量的 view/reshape/transpose/contiguous 链
                （覆盖 stride/aliasing 分发路径）
    fctx_chain  种子产物张量的 sin→tanh→clamp→exp→sigmoid 算子链
                （覆盖 elementwise kernel 序列路径）

正确性：每个变体 = 前缀 + 缩进/包裹种子主体 + 后缀，生成后 ast.parse
校验（种子可解析则变体必可解析）；目标 API 调用词边界仍须存在；行数
上限 200。幂等：目录已有 fctx_*.py 跳过。

开关：config.FCTX_MUTATION（默认开，SF_CTX_MUTATE=0 关闭）。
"""

import ast
import json
import os
import re

import config
import fused_fuzz
from fused_fuzz import touch_progress
from logger import logger

MAX_LINES = 300

# ---------------------------------------------------------------------------
# 上下文模板
# ---------------------------------------------------------------------------
# grad 上下文：monkeypatch 常用张量构造函数，使其产出 requires_grad 输入；
# 种子主体原样执行；尾部对第一个"带 grad_fn 的张量"做 backward。
# 若种子未用这些构造函数或路径不可微，退化为普通执行（无害）。
_GRAD_PREFIX = (
    "import torch as _fctx_T\n"
    "def _fctx_mk(_fn):\n"
    "    def _wrap(*_a, **_k):\n"
    "        _t = _fn(*_a, **_k)\n"
    "        try:\n"
    "            if _fctx_T.is_tensor(_t) and _t.is_floating_point():\n"
    "                return _t.clone().detach().requires_grad_(True)\n"
    "        except Exception:\n"
    "            pass\n"
    "        return _t\n"
    "    return _wrap\n"
    "for _nm in ('tensor', 'randn', 'rand', 'zeros', 'ones', 'full', 'arange'):\n"
    "    _f = getattr(_fctx_T, _nm, None)\n"
    "    if _f is not None:\n"
    "        try:\n"
    "            setattr(_fctx_T, _nm, _fctx_mk(_f))\n"
    "        except Exception:\n"
    "            pass\n"
)
_GRAD_SUFFIX = (
    "_fctx_out = None\n"
    "for _nm, _v in list(globals().items()):\n"
    "    if _nm.startswith('_fctx'):\n"
    "        continue\n"
    "    try:\n"
    "        if _fctx_T.is_tensor(_v) and _v.requires_grad and _v.grad_fn is not None:\n"
    "            _fctx_out = _v\n"
    "            break\n"
    "    except Exception:\n"
    "        pass\n"
    "if _fctx_out is not None:\n"
    "    try:\n"
    "        _fctx_T.autograd.backward(_fctx_out)\n"
    "    except Exception:\n"
    "        pass\n"
)


def _indent_block(code: str, step: str = "    ") -> str:
    lines = code.rstrip("\n").split("\n")
    out = []
    for ln in lines:
        if ln.strip():
            out.append(step + ln)
        else:
            out.append("")
    return "\n".join(out)


def _build_variants(seed_code: str):
    """返回 [(tag, code), ...]（全部通过 ast.parse 与目标调用校验）。"""
    body = seed_code.strip()
    indented = _indent_block(body)
    cands = []
    cands.append(("z9_fctx_grad", _GRAD_PREFIX + "\n" + indented + "\n" + _GRAD_SUFFIX))
    cands.append(("z9_fctx_comp",
                  "import torch as _fctx_T\n"
                  "def _fctx_main():\n" + indented + "\n"
                  "\n"
                  "_fctx_main = _fctx_T.compile(_fctx_main)\n"
                  "_fctx_main()\n"))
    cands.append(("z9_fctx_infer",
                  "import torch as _fctx_T\n"
                  "with _fctx_T.inference_mode():\n" + indented + "\n"))
    cands.append(("z9_fctx_amp",
                  "import torch as _fctx_T\n"
                  "with _fctx_T.amp.autocast(device_type='cpu', dtype=_fctx_T.bfloat16):\n"
                  + indented + "\n"))
    cands.append(("z9_fctx_f16",
                  "import torch as _fctx_T\n"
                  "_fctx_T.set_default_dtype(_fctx_T.float16)\n"
                  + body + "\n"))
    cands.append(("z9_fctx_f64",
                  "import torch as _fctx_T\n"
                  "_fctx_T.set_default_dtype(_fctx_T.float64)\n"
                  + body + "\n"))
    # ---- round-3 新增：4 个语义不变量/图/序列方向（确定性，无 LLM） ----
    # [fx] 符号图：把种子主体包装成函数做 torch.fx.symbolic_trace（覆盖 fx 图构建/
    #      IR 节点路径）；trace 失败则无害退化。
    cands.append(("z9_fctx_fx",
                  "import torch as _fctx_T\n"
                  "\n"
                  "def _fctx_main():\n" + indented + "\n"
                  "\n"
                  "try:\n"
                  "    _fctx_gm = _fctx_T.fx.symbolic_trace(_fctx_main)\n"
                  "except Exception:\n"
                  "    _fctx_gm = None\n"
                  "if _fctx_gm is not None:\n"
                  "    try:\n"
                  "        _fctx_gm.forward()\n"
                  "    except Exception:\n"
                  "        pass\n"))
    # [save] 保存/加载往返：先对探针张量做一次 BytesIO save/load（覆盖序列化 C++
    #        路径），再原样执行种子。
    cands.append(("z9_fctx_save",
                  "import torch as _fctx_T\n"
                  "import io as _fctx_io\n"
                  "_fctx_buf = _fctx_io.BytesIO()\n"
                  "try:\n"
                  "    _fctx_T.save(_fctx_T.tensor([1.0, 2.0]), _fctx_buf)\n"
                  "    _fctx_buf.seek(0)\n"
                  "    _fctx_T.load(_fctx_buf)\n"
                  "except Exception:\n"
                  "    pass\n"
                  + body + "\n"))
    # [view] 视图/别名语义：对种子产出的首个张量做 view/reshape/transpose/
    #        contiguous/flatten 链（覆盖 stride/aliasing 分发路径）。
    cands.append(("z9_fctx_view",
                  "import torch as _fctx_T\n"
                  + body + "\n"
                  "for _nm, _v in list(globals().items()):\n"
                  "    if _nm.startswith('_fctx'):\n"
                  "        continue\n"
                  "    try:\n"
                  "        if _fctx_T.is_tensor(_v) and _v.numel() > 0:\n"
                  "            _w = _v.clone()\n"
                  "            _w2 = _w.reshape(-1)\n"
                  "            _w3 = _w2.reshape(_w.shape)\n"
                  "            _w4 = _w.transpose(0, 1) if _w.dim() > 1 else _w\n"
                  "            _w5 = _w4.contiguous()\n"
                  "            _w6 = _w5.flatten()\n"
                  "            break\n"
                  "    except Exception:\n"
                  "        pass\n"))
    # [chain] 算子链：对种子产出的首个张量追加 sin→tanh→clamp→exp→sigmoid
    #         五段算子链（覆盖 elementwise kernel 与 in-graph 算子序列路径）。
    cands.append(("z9_fctx_chain",
                  "import torch as _fctx_T\n"
                  + body + "\n"
                  "for _nm, _v in list(globals().items()):\n"
                  "    if _nm.startswith('_fctx'):\n"
                  "        continue\n"
                  "    try:\n"
                  "        if _fctx_T.is_tensor(_v) and _v.numel() > 0:\n"
                  "            _t = _v.float().clone()\n"
                  "            _t1 = _fctx_T.sin(_t)\n"
                  "            _t2 = _fctx_T.tanh(_t1)\n"
                  "            _t3 = _fctx_T.clamp(_t2, -1, 1)\n"
                  "            _t4 = _fctx_T.exp(_t3)\n"
                  "            _t5 = _fctx_T.sigmoid(_t4)\n"
                  "            break\n"
                  "    except Exception:\n"
                  "        pass\n"))
    out = []
    for tag, code in cands:
        code = code if code.endswith("\n") else code + "\n"
        if len(code.splitlines()) > MAX_LINES:
            continue
        try:
            ast.parse(code)
        except SyntaxError:
            continue
        out.append((tag, code))
    return out


# ---------------------------------------------------------------------------
# TensorFlow 专属 10 个确定性功能上下文（round-4 TF 腿）
#   与 PT 版结构对齐（grad/jit/autograph/amp/f16/f64/save/view/chain/graph），
#   每个 = 1 个正交编辑，全部 ast.parse 校验 + 目标调用词边界保留，无 LLM。
# ---------------------------------------------------------------------------
def _build_variants_tf(seed_code: str):
    """TF 版：返回 [(tag, code), ...]。import 用 _T 别名，避免与种子内 tf 冲突。"""
    body = seed_code.strip()
    indented = _indent_block(body)
    cands = []
    # [grad] GradientTape：float 构造器 monkeypatch 成 tf.Variable（可微），
    #        对首个 float 输出张量做 tape.gradient（覆盖 autodiff 引擎 + grad 核）。
    cands.append(("z9_fctx_grad",
                  "import tensorflow as _T\n"
                  "def _fctx_mk(_fn):\n"
                  "    def _wrap(*_a, **_k):\n"
                  "        _t = _fn(*_a, **_k)\n"
                  "        try:\n"
                  "            if _T.is_tensor(_t) and _t.dtype.is_floating:\n"
                  "                return _T.Variable(_t)\n"
                  "        except Exception:\n"
                  "            pass\n"
                  "        return _t\n"
                  "    return _wrap\n"
                  "for _nm in ('constant', 'ones', 'zeros'):\n"
                  "    _f = getattr(_T, _nm, None)\n"
                  "    if _f is not None:\n"
                  "        try:\n"
                  "            setattr(_T, _nm, _fctx_mk(_f))\n"
                  "        except Exception:\n"
                  "            pass\n"
                  "_fctx_tape = _T.GradientTape(persistent=True)\n"
                  "with _fctx_tape:\n" + indented + "\n"
                  "_fctx_srcs = _fctx_tape.watched_variables()\n"
                  "if _fctx_srcs:\n"
                  "    for _nm, _v in list(globals().items()):\n"
                  "        if _nm.startswith('_fctx'):\n"
                  "            continue\n"
                  "        try:\n"
                  "            if _T.is_tensor(_v) and _v.dtype.is_floating:\n"
                  "                _fctx_tape.gradient(_v, sources=_fctx_srcs)\n"
                  "                break\n"
                  "        except Exception:\n"
                  "            pass\n"))
    # [jit] XLA/JIT：tf.function(jit_compile=True) 包裹整个种子（覆盖 XLA 编译路径）。
    cands.append(("z9_fctx_jit",
                  "import tensorflow as _T\n"
                  "def _fctx_main():\n" + indented + "\n"
                  "_fctx_fn = _T.function(_fctx_main, jit_compile=True)\n"
                  "try:\n"
                  "    _fctx_fn()\n"
                  "except Exception:\n"
                  "    _fctx_main()\n"))
    # [autograph] 自动图化：tf.autograph.to_code 把种子函数转成 TF 图代码
    #             （覆盖 autograph python->graph 转换路径），再执行原函数。
    cands.append(("z9_fctx_autograph",
                  "import tensorflow as _T\n"
                  "def _fctx_main():\n" + indented + "\n"
                  "try:\n"
                  "    _fctx_src = _T.autograph.to_code(_fctx_main)\n"
                  "except Exception:\n"
                  "    _fctx_src = None\n"
                  "_fctx_main()\n"))
    # [amp] 混合精度：全局策略 mixed_float16 前缀（覆盖 mixed precision 分发）。
    cands.append(("z9_fctx_amp",
                  "import tensorflow as _T\n"
                  "try:\n"
                  "    _T.keras.mixed_precision.set_global_policy('mixed_float16')\n"
                  "except Exception:\n"
                  "    pass\n" + body + "\n"))
    # [f16] float16 全局策略前缀（覆盖 dtype 分发）。
    cands.append(("z9_fctx_f16",
                  "import tensorflow as _T\n"
                  "try:\n"
                  "    _T.keras.mixed_precision.set_global_policy('float16')\n"
                  "except Exception:\n"
                  "    pass\n" + body + "\n"))
    # [f64] float64 全局策略前缀（覆盖 dtype 分发）。
    cands.append(("z9_fctx_f64",
                  "import tensorflow as _T\n"
                  "try:\n"
                  "    _T.keras.mixed_precision.set_global_policy('float64')\n"
                  "except Exception:\n"
                  "    pass\n" + body + "\n"))
    # [save] 序列化往返：tf.Module 探针 tf.saved_model.save/load 后执行种子
    #        （覆盖 SavedModel 序列化 C++ 路径）。
    cands.append(("z9_fctx_save",
                  "import tensorflow as _T\n"
                  "import tempfile as _fctx_tmp\n"
                  "try:\n"
                  "    class _FMod(_T.Module):\n"
                  "        def __init__(self):\n"
                  "            self.v = _T.Variable([1.0, 2.0])\n"
                  "    _fm = _FMod()\n"
                  "    _d = _fctx_tmp.mkdtemp()\n"
                  "    _T.saved_model.save(_fm, _d)\n"
                  "    _T.saved_model.load(_d)\n"
                  "except Exception:\n"
                  "    pass\n" + body + "\n"))
    # [view] 视图/形状链：对首个张量做 reshape/transpose/squeeze/expand_dims/flatten
    #        （覆盖 shape/aliasing 分发路径）。
    cands.append(("z9_fctx_view",
                  "import tensorflow as _T\n" + body + "\n"
                  "for _nm, _v in list(globals().items()):\n"
                  "    if _nm.startswith('_fctx'):\n"
                  "        continue\n"
                  "    try:\n"
                  "        if _T.is_tensor(_v) and _T.size(_v) > 0:\n"
                  "            _w = _v\n"
                  "            _w2 = _T.reshape(_w, [-1])\n"
                  "            _w3 = _T.reshape(_w2, _T.shape(_v))\n"
                  "            _w4 = _T.transpose(_w) if _T.rank(_v) > 1 else _w\n"
                  "            _w5 = _T.squeeze(_w4)\n"
                  "            _w6 = _T.expand_dims(_w5, 0)\n"
                  "            _w7 = _T.flatten(_w6)\n"
                  "            break\n"
                  "    except Exception:\n"
                  "        pass\n"))
    # [chain] 算子链：sin->tanh->clip_by_value->exp->sigmoid（覆盖 elementwise 核序列）。
    cands.append(("z9_fctx_chain",
                  "import tensorflow as _T\n" + body + "\n"
                  "for _nm, _v in list(globals().items()):\n"
                  "    if _nm.startswith('_fctx'):\n"
                  "        continue\n"
                  "    try:\n"
                  "        if _T.is_tensor(_v) and _T.size(_v) > 0 and _v.dtype.is_floating:\n"
                  "            _t = _T.cast(_v, _T.float32)\n"
                  "            _t1 = _T.sin(_t)\n"
                  "            _t2 = _T.tanh(_t1)\n"
                  "            _t3 = _T.clip_by_value(_t2, -1, 1)\n"
                  "            _t4 = _T.exp(_t3)\n"
                  "            _t5 = _T.sigmoid(_t4)\n"
                  "            break\n"
                  "    except Exception:\n"
                  "        pass\n"))
    # [graph] 具体函数/图构建：tf.function -> get_concrete_function -> 调用
    #         （覆盖 graph mode 分发 + 具体函数构建路径）。
    cands.append(("z9_fctx_graph",
                  "import tensorflow as _T\n"
                  "def _fctx_main():\n" + indented + "\n"
                  "try:\n"
                  "    _cf = _T.function(_fctx_main).get_concrete_function()\n"
                  "    _cf()\n"
                  "except Exception:\n"
                  "    _fctx_main()\n"))
    # [opsweep] 算子广度扫（P1，无 LLM）：对种子输出张量逐一施加
    #        math/nn/array/reduce/linalg/控制流 算子库。差距主体（48.1%）在
    #        gen_*_ops 自动生成包装层："每 op 至少被调一次"是最高收益路径
    #        （每次调用命中包装体 + kernel 分发，失败也只损失单个 try/except）。
    _ops = ("lambda x: _T.exp(x), lambda x: _T.log(x + 1e-6), lambda x: _T.sqrt(_T.abs(x)),\n"
            "     lambda x: _T.negative(x), lambda x: _T.abs(x), lambda x: _T.square(x),\n"
            "     lambda x: _T.tanh(x), lambda x: _T.sin(x), lambda x: _T.cos(x),\n"
            "     lambda x: _T.sign(x), lambda x: _T.floor(x), lambda x: _T.ceil(x),\n"
            "     lambda x: _T.round(x), lambda x: _T.rsqrt(_T.abs(x) + 1e-6), lambda x: _T.add(x, x),\n"
            "     lambda x: _T.multiply(x, x), lambda x: _T.subtract(x, 1.0), lambda x: _T.divide(_T.abs(x) + 1e-6, _T.abs(x) + 1e-6),\n"
            "     lambda x: _T.nn.relu(x), lambda x: _T.nn.relu6(x), lambda x: _T.nn.softmax(x),\n"
            "     lambda x: _T.nn.sigmoid(x), lambda x: _T.nn.elu(x), lambda x: _T.nn.leaky_relu(x),\n"
            "     lambda x: _T.nn.log_softmax(x), lambda x: _T.nn.softplus(x), lambda x: _T.nn.softsign(x),\n"
            "     lambda x: _T.reshape(x, [-1]), lambda x: _T.transpose(x), lambda x: _T.expand_dims(x, 0),\n"
            "     lambda x: _T.squeeze(x), lambda x: _T.stack([x, x]), lambda x: _T.concat([x, x], axis=0),\n"
            "     lambda x: _T.where(_T.greater(x, 0), x, x), lambda x: _T.flip(x), lambda x: _T.roll(x, 1),\n"
            "     lambda x: _T.clip_by_value(x, -1, 1), lambda x: _T.gather(x, [0]), lambda x: _T.one_hot(_T.cast(x, _T.int32), 4),\n"
            "     lambda x: _T.reduce_sum(x), lambda x: _T.reduce_mean(x), lambda x: _T.reduce_max(x),\n"
            "     lambda x: _T.reduce_min(x), lambda x: _T.reduce_prod(x), lambda x: _T.argmax(x),\n"
            "     lambda x: _T.argmin(x), lambda x: _T.nn.top_k(x, 2), lambda x: _T.linalg.norm(x),\n"
            "     lambda x: _T.linalg.det(x), lambda x: _T.linalg.inv(x), lambda x: _T.linalg.svd(x),\n"
            "     lambda x: _T.linalg.cholesky(x), lambda x: _T.linalg.qr(x), lambda x: _T.linalg.eigh(x),\n"
            "     lambda x: _T.diag(x), lambda x: _T.diag_part(x), lambda x: _T.matrix_transpose(x),\n"
            "     lambda x: _T.tensordot(x, x, 1), lambda x: _T.matmul(x, x), lambda x: _T.linalg.pinv(x),\n"
            "     lambda x: _T.cond(True, lambda: x, lambda: x), lambda x: _T.map_fn(lambda y: y, x),\n")
    cands.append(("z9_fctx_opsweep",
                  "import tensorflow as _T\n"
                  + body + "\n"
                  "_fctx_ts = []\n"
                  "for _nm, _v in list(globals().items()):\n"
                  "    if _nm.startswith('_fctx'):\n"
                  "        continue\n"
                  "    try:\n"
                  "        if _T.is_tensor(_v) and _T.size(_v) > 0 and _T.size(_v) <= 65536:\n"
                  "            _fctx_ts.append(_v)\n"
                  "            if len(_fctx_ts) >= 2:\n"
                  "                break\n"
                  "    except Exception:\n"
                  "        pass\n"
                  "_fctx_ops = [\n" + _ops + "]\n"
                  "for _t in _fctx_ts:\n"
                  "    try:\n"
                  "        _x = _t if _t.dtype.is_floating else _T.cast(_t, _T.float32)\n"
                  "    except Exception:\n"
                  "        continue\n"
                  "    for _f in _fctx_ops:\n"
                  "        try:\n"
                  "            _f(_x)\n"
                  "        except Exception:\n"
                  "            pass\n"))
    # [keras] Keras 训练回路（P2，无 LLM）：取首个非空输出张量为输入，建
    #        最小 Sequential→fit(1 epoch)→predict→evaluate，命中 keras/engine
    #        （training 765/training_v1 868）、layers、callbacks、loss 路径。
    cands.append(("z9_fctx_keras",
                  "import tensorflow as _T\n"
                  + body + "\n"
                  "for _nm, _v in list(globals().items()):\n"
                  "    if _nm.startswith('_fctx'):\n"
                  "        continue\n"
                  "    try:\n"
                  "        if _T.is_tensor(_v) and _T.size(_v) > 0:\n"
                  "            _x = _T.cast(_v, _T.float32)\n"
                  "            if _T.size(_x) > 64:\n"
                  "                _x = _x[:16]\n"
                  "            _m = _T.keras.Sequential([_T.keras.layers.Dense(8, activation='relu')])\n"
                  "            _y = _m(_x)\n"
                  "            _m.compile(optimizer='sgd', loss='mse')\n"
                  "            _m.fit(_x, _y, epochs=1, batch_size=4, verbose=0)\n"
                  "            _m.predict(_x[:4], verbose=0)\n"
                  "            _m.evaluate(_x, _y, verbose=0)\n"
                  "            break\n"
                  "    except Exception:\n"
                  "        pass\n"))
    # [dataset] tf.data 管道（P3，无 LLM）：from_tensor_slices→map→batch→
    #        shuffle→repeat→prefetch→迭代 + flat_map/window 组合，命中
    #        gen_dataset_ops（3109）/gen_experimental_dataset_ops（4169）
    #        与 python/data 管道分发路径。
    cands.append(("z9_fctx_dataset",
                  "import tensorflow as _T\n"
                  + body + "\n"
                  "for _nm, _v in list(globals().items()):\n"
                  "    if _nm.startswith('_fctx'):\n"
                  "        continue\n"
                  "    try:\n"
                  "        if _T.is_tensor(_v) and _T.size(_v) > 0:\n"
                  "            _x = _T.cast(_v, _T.float32)\n"
                  "            _ds = _T.data.Dataset.from_tensor_slices(_x)\n"
                  "            _ds = _ds.map(lambda t: t + 1.0, num_parallel_calls=2)\n"
                  "            _ds = _ds.batch(4)\n"
                  "            _ds = _ds.shuffle(4)\n"
                  "            _ds = _ds.repeat(2)\n"
                  "            _ds = _ds.prefetch(4)\n"
                  "            for _b in _ds.take(3):\n"
                  "                pass\n"
                  "            _ds2 = _T.data.Dataset.from_tensor_slices((_x, _x))\n"
                  "            _ds2 = _ds2.flat_map(lambda p: _T.data.Dataset.from_tensor_slices(p[0]))\n"
                  "            _ds2 = _ds2.window(2).flatten()\n"
                  "            for _b in _ds2.take(2):\n"
                  "                pass\n"
                  "            break\n"
                  "    except Exception:\n"
                  "        pass\n"))
    out = []
    for tag, code in cands:
        code = code if code.endswith("\n") else code + "\n"
        if len(code.splitlines()) > MAX_LINES:
            continue
        try:
            ast.parse(code)
        except SyntaxError:
            continue
        out.append((tag, code))
    return out


def _build_variants_lib(seed_code: str, lib: str = "pytorch"):
    """按库分发：tensorflow -> TF 版 10 上下文；其余 -> PT 版。"""
    if lib == "tensorflow":
        return _build_variants_tf(seed_code)
    return _build_variants(seed_code)


def fctx_mutate_api(api_name, seed_code, output_dir, result_dir,
                    endpoint=None, lib="pytorch"):
    """物化 fctx 变体到 output_dir（fctx_<tag>.py）并提交融合执行。

    lib='tensorflow' 时使用 TF 专属 10 上下文；其余用 PT 版。
    返回物化数量（0 = 无有效变体/已存在）。幂等。
    """
    if not getattr(config, "FCTX_MUTATION", True):
        return 0
    existing = (set(os.listdir(output_dir)) if os.path.isdir(output_dir)
                else set())
    tail = re.escape(api_name.split(".")[-1])
    base_ok = re.search(r"\b" + tail + r"\s*\(", seed_code) is not None
    if not base_ok:
        return 0
    n = 0
    meta = []
    for tag, code in _build_variants_lib(seed_code, lib):
        if not re.search(r"\b" + tail + r"\s*\(", code):
            continue
        fn = tag + ".py"
        if fn in existing:
            continue   # 逐 tag 幂等：已存在的文件不重写（case 索引按落位固定）
        with open(os.path.join(output_dir, fn), "w", encoding="utf-8") as f:
            f.write(code)
        existing.add(fn)
        n += 1
        meta.append({"file": fn, "api": api_name, "context": tag})
    if meta:
        with open(os.path.join(output_dir, "z9_fctx_meta.jsonl"), "a",
                  encoding="utf-8") as f:
            for rec in meta:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        fused_fuzz.submit_fused(output_dir, result_dir)
    return n
