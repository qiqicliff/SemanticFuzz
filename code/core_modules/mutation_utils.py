"""
变异工具：AST 变异点的生成、应用与执行。

两条路径（与 DLF_LLM_old/src 和 src_old 逻辑一致）：
    mutate_and_save  — 文件式变异测试（DLF_LLM_old 方法，主路径）：
                       逐变异点生成变体代码落盘，交给 fuzz_api 执行并记录
                       success / runerror / runcrash / timeout。
    mutate_and_diff  — 差分预言机路径（src_old 方法，可选）：
                       变异代码直接交给 AsyncLLMDifferentialOracle 做
                       CPU/CUDA 差分，触发不一致时由预言机分类保存。
"""

import ast
import os
import re
import copy

import astor
import openai

from mutation_manager import mutate_data
from logger import logger
import config
import fuzz_api
import fused_fuzz
from mutation_counter import MutationCounter
from global_config import global_config
from oracle_config import OracleConfig
from api_call_transformer import ApiCallTransformer, get_full_api_name

lib_name = global_config.lib_name
RESULT_DIR = global_config.fuzz_result


def api_series_code(raw_code, target_api):
    """API 序列替换模块：为核心输入增加一层库内前置 API 处理。"""
    prompt = f"""
根据实际场景，推荐适合下面代码的pytorch API :{target_api.split('.')[0]}.xxx ({target_api.split('.')[0]}中实际存在且可用的api)，将上述代码中{target_api}的核心输入增加一层由{target_api.split('.')[0]}.xxx处理的逻辑，其他部分逻辑不变。
保持约束语法正确，使得程序能够正常运行，仅返回源码,清除注释，不需要其他任何内容
{raw_code}
"""
    client = openai.OpenAI(
        api_key=OracleConfig.LLM_API_KEY,
        base_url=OracleConfig.LLM_BASE_URL,
    )
    messages = [{"role": "user", "content": prompt}]
    try:
        response = client.chat.completions.create(
            model=OracleConfig.LLM_MODEL,
            messages=messages,
            stream=False,
            timeout=30,
        )
        res = response.choices[0].message.content.strip()
        if res.startswith("```python"):
            res = res[len("```python"):].lstrip()
        if res.endswith("```"):
            res = res[:-3].rstrip()
        return res
    except Exception as e:
        logger.error(f"api_series_code 调用失败: {e}")
        return ""


def save_transformed_code(transformed_code, filename):
    """保存变异后的代码到文件"""
    with open(filename, 'w') as f:
        f.write(transformed_code)


def _is_skip_api(api_name: str, target_api: str = "", kind: str = "") -> bool:
    """SF3 白名单过滤：跳过"输入点 API + 测试目标 DL API"之外的调用。

    与 round-1 黑名单（只跳张量构造类）相反：现在默认全部跳过，仅放行
    输入点 API（tensor 构造/随机/常量类，见 ast_targets.INPUT）与测试
    目标 DL API（末 1-2 段后缀匹配，兼容 Beta / F.relu 等别名）。
    按变异点类型（transformer 的 kind 字段）：
      - assign（赋值点，assig_*）：无条件跳过（用户裁定：白名单默认
        不含 assig_*）；
      - name_arg（变量名实参）：放行——关键 API（输入点/目标）的
        参数做边界替换（变量名实参替换为边界取值）；
      - call_lit（字面量参数/kwarg）：仅当调用属于输入点 API 或目标
        API 时放行。
    SF_AST_WHITELIST=0 退回 round-1 黑名单行为（仅跳构造类，不做
    kind 过滤）。
    """
    if config.AST_WHITELIST:
        if (api_name or "").startswith("assig_") or kind == "assign":
            return True
        # round-3（用户裁定）：name_arg 不再无条件跳过——关键 API
        # （输入点/目标 API）的变量名实参同样做边界替换（见下方放行逻辑）
        if kind == "assign":
            return True
        from ast_targets import is_ast_target
        return not is_ast_target(api_name, target_api)
    # 旧黑名单（round-1 行为，原样）：只跳过张量构造类（构造点变异无意义）
    name = (api_name or "").rsplit(".", 1)[-1]
    return any(k in name for k in (
        'rand', 'normal', 'uniform', 'empty', 'zeros', 'ones', 'full',
        'eye', 'arange', 'linspace', 'tensor', 'manual_seed', 'print'))


def mutate_and_save(transformer, parsed_code, output_dir):
    """
    文件式变异测试（DLF_LLM_old 方法）。

    遍历 transformer.mutate_list 的每个变异点，用 mutate_data 生成该点的
    全部变异取值；每个取值应用回 AST 得到一个变体代码，落盘后统一交给
    fuzz_api 执行（success / runerror / runcrash / timeout 分类记录）。
    """
    transformer.mutate_id = 0
    pyfiles = []
    counter = MutationCounter.get_instance()
    # 调用内变异去重：同 AST（含常量）的变体不重复落盘/执行（实测 0.5-4.2%
    # 为真重复；顺带滤掉"无操作"变异 = 与种子完全相同的变体）。
    # 只在本调用生成的变体间去重，不扫旧文件——断点续跑的目录由
    # fused_fuzz._done_case_indices 按结果续跑，互不干扰。
    from semantic_dedup import ast_key
    _seen_mut = set()
    # 每目录参数变体预算上限（config.PARAM_VARIANT_CAP，SF_PARAM_CAP 覆盖；
    # 0=不限量=round-1 行为）：预算让给功能变体（fctx/func2/mirror），
    # 保证"每 API 都执行到"而不是"少数目录堆满"。
    _pvcap = config.PARAM_VARIANT_CAP
    try:
        _sk0 = ast_key(open(os.path.join(output_dir, "0_seed.py"),
                            encoding="utf-8", errors="replace").read())
        if _sk0:
            _seen_mut.add(_sk0)
    except Exception:
        pass
    # SF3 白名单：目标 API = transformer.api_name 去掉 __cN 目录后缀
    # （SF-Direct 分叉目录带 _direct 后缀，一并去掉）
    _target_api = re.sub(r"__c\d+(?:_direct)?$", "",
                         transformer.api_name or "")
    for idx, mutation in enumerate(transformer.mutate_list):
        if _pvcap and len(pyfiles) >= _pvcap:
            break
        api_name_i = mutation["api_name"]
        if _is_skip_api(api_name_i, _target_api, mutation.get("kind", "")):
            continue
        temp_mutation = copy.deepcopy(mutation)
        try:
            mutation_list = mutate_data(temp_mutation)

            for i, mutation_i in enumerate(mutation_list):
                if _pvcap and len(pyfiles) >= _pvcap:
                    break
                transformer_copy = copy.deepcopy(transformer)
                tmp_code = copy.deepcopy(parsed_code)
                transformer_copy.mutate_list[idx] = mutation_i
                logger.debug(f"[+] Successful! Mutating : {transformer_copy.mutate_list[idx]}")

                transformer_copy.is_mutate = True
                transformer_copy.mutate_list[idx]['is_mutate'] = True
                transformed_code = transformer_copy.visit(tmp_code)
                modified_code = astor.to_source(transformed_code,
                                                indent_with=' ' * 4,
                                                add_line_information=False)
                _mk = ast_key(modified_code)
                if _mk is not None and _mk in _seen_mut:
                    continue   # 同构变体：跳过落盘（零边际覆盖，省执行时间）
                if _mk is not None:
                    _seen_mut.add(_mk)
                counter.increment()
                # SF3：AST 变体名带前缀（默认 zz*，排序位于 func_*/m_*/z9_*
                # 之后），保证 AST-last 两阶段物化时不改变既有 case 序号。
                filename = f"{config.AST_FILE_PREFIX}{idx+1}_{i}.py"
                save_transformed_code(modified_code, os.path.join(output_dir, filename))
                pyfiles.append(os.path.join(output_dir, filename))
                del transformer_copy
                del tmp_code
        except Exception as e:
            logger.error(f"[-] Mutate Failed : {transformer.api_name}: {e}")

    # 执行模糊测试：融合模式（默认）把本 API 全部变体融进一个落盘的
    # __fused__.py 一次性执行（只付一次库导入成本），异步提交；
    # SF_FUZZ_FUSED=0 退回逐变体子进程模式（同步）。
    if config.FUZZ_FUSED and pyfiles:
        fused_fuzz.submit_fused(output_dir, RESULT_DIR)
    else:
        fuzz_api.fuzz_api(RESULT_DIR, pyfiles)
    return pyfiles


async def mutate_and_diff(transformer: ApiCallTransformer,
                          parsed_code: ast.AST,
                          api_name: str,
                          oracle,
                          semaphore,
                          save_threshold: int = 1) -> int:
    """
    AST 变异并直接调用差分预言机测试，不落盘中间文件。
    仅在触发异常/不一致（confidence>=save_threshold）时由预言机分类保存。
    返回发现的漏洞数量。
    """
    transformer.mutate_id = 0
    counter = MutationCounter.get_instance()
    vulnerabilities_found = 0

    _target_api = re.sub(r"__c\d+$", "", transformer.api_name or "")
    for idx, mutation in enumerate(transformer.mutate_list):
        api_name_i = mutation["api_name"]
        if _is_skip_api(api_name_i, _target_api, mutation.get("kind", "")):
            continue
        temp_mutation = copy.deepcopy(mutation)
        try:
            mutation_list = mutate_data(temp_mutation)
            for i, mutation_i in enumerate(mutation_list):
                transformer_copy = copy.deepcopy(transformer)
                tmp_code = copy.deepcopy(parsed_code)
                transformer_copy.mutate_list[idx] = mutation_i
                transformer_copy.is_mutate = True
                transformer_copy.mutate_list[idx]['is_mutate'] = True
                transformed_code = transformer_copy.visit(tmp_code)

                # 生成源码字符串
                modified_code = astor.to_source(transformed_code,
                                                indent_with=' ' * 4,
                                                add_line_information=False)
                counter.increment()

                # test_id 基于 api_name 与索引
                test_id = f"{api_name}_{idx+1}_{i}"

                async with semaphore:
                    test_result = await oracle.test_code_differential(modified_code, test_id)
                    oracle_result = await oracle.analyze_with_llm(test_result)
                    if int(oracle_result.confidence) >= save_threshold:
                        vulnerabilities_found += 1

                del transformer_copy
                del tmp_code
        except Exception as e:
            logger.error(f"[-] Mutate Failed : {transformer.api_name}: {e}")

    return vulnerabilities_found


def extract_api_names(parsed_code: ast.AST) -> set:
    """遍历 AST 提取所有调用的完整 API 名称集合。"""
    api_names = set()

    class CallVisitor(ast.NodeVisitor):
        def visit_Call(self, node: ast.Call):
            try:
                name = get_full_api_name(node.func)
                if name and name != "Unknown":
                    api_names.add(name)
            except Exception:
                pass
            self.generic_visit(node)

    CallVisitor().visit(parsed_code)
    return api_names
