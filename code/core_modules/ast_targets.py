"""AST 边界变异白名单（SF3）：只对"输入点 API + 测试目标 DL API"的
参数做边界替换变异，其余调用（模型/优化器/中间算子等）与赋值点
（assig_*）一律不变异。

背景：round-1 的 AST 对全部调用点做边界替换，产生大量低杠杆样本
（SF/PT 11,357 个 AST 变体，13% 成功率）。SF3 按用户决策收敛为：
  * 输入点 API（张量构造/常量/随机/范围类，见 INPUT 集合，按库区分）
  * 测试目标 DL API（api 名末 1-2 段后缀匹配，兼容 Beta / F.relu 等
    别名调用）
两者之外的调用点与 assig_* 赋值点默认全部跳过。

开关（src/config.py）：
  SF_AST_WHITELIST   默认 1；=0 退回旧黑名单逻辑（_is_skip_api）
  SF_AST_AFTER_SUCCESS 默认 1；=0 时 AST 不再要求种子先运行成功
"""

import os

# 输入点 API 末段名（小写、不分大小写匹配）。
# torch 与 oneflow 的 API 形态一致，共用 _T。
_T = {
    # 张量构造
    "tensor", "as_tensor", "from_numpy", "frombuffer", "from_floatbuffer",
    "from_file", "scalar_tensor", "sparse_coo_tensor", "sparse_csr_tensor",
    "sparse_tensor", "zeros", "zeros_like", "ones", "ones_like",
    "empty", "empty_like", "full", "full_like", "arange", "linspace",
    "eye", "meshgrid",
    # 随机
    "rand", "randn", "randint", "randperm", "random", "random_",
    "randn_", "rand_", "normal", "normal_", "uniform", "uniform_",
    "bernoulli",
    # 常量/形状
    "constant", "fill", "stack", "where", "one_hot", "sequence_mask",
    "expand_dims",
}

_TF = {
    "constant", "constant_v2", "tensors", "convert_to_tensor",
    "random_normal", "random_uniform", "random_gamma", "random_poisson",
    "random_binomial", "random_truncated_normal", "random_shuffle",
    "random_categorical", "random_logit_normal", "random_multinomial",
    "where", "range", "arange", "linspace",
    "zeros", "zeros_like", "ones", "ones_like", "empty", "empty_like",
    "fill", "meshgrid", "stack", "concat", "identity", "expand_dims",
    "tile", "one_hot", "sequence_mask",
}

_SETS = {"pytorch": _T, "oneflow": _T, "tensorflow": _TF}


def _lib_key(lib):
    k = (lib or "").strip().lower()
    if k.startswith("tf") or "tensorflow" in k:
        return "tensorflow"
    if k.startswith("oneflow") or k == "of":
        return "oneflow"
    return "pytorch"


def input_point_set(lib=None):
    """按库返回输入点 API 末段名集合（小写）。"""
    if lib is None:
        lib = os.environ.get("SF_LIB_HINT", "pytorch")
    return _SETS[_lib_key(lib)]


def _suffix_match(call_name, target_api):
    """末 1-2 段后缀匹配（大小写不敏感）：兼容 Beta / F.relu / nn.Beta 等
    别名调用。末 2 段精确匹配优先，末 1 段兜底。"""
    t = [s.lower() for s in (target_api or "").split(".") if s]
    if len(t) < 2:
        return (call_name or "").lower() == (target_api or "")
    c = [s.lower() for s in call_name.split(".") if s]
    if len(c) >= 2 and c[-2:] == t[-2:]:
        return True
    return c[-1] == t[-1]


def is_ast_target(call_name, target_api, lib=None):
    """变异点调用名是否属于"输入点 API 或测试目标 API"。

    call_name: api_call_transformer.get_full_api_name 返回的调用全名
               （如 torch.randn / F.relu / Beta / x）
    target_api: 被测 API 全名（如 torch.distributions.Beta）
    """
    if not call_name or call_name == "Unknown":
        return False
    seg = call_name.rsplit(".", 1)[-1].lower()
    if seg in input_point_set(lib):
        return True
    return _suffix_match(call_name, target_api)
