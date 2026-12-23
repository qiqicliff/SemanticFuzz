"""
变异测试入口：对生成的测试代码做 AST 变异并执行。

默认路径（DLF_LLM_old 变异方法）：
    种子代码 -> ApiCallTransformer 收集变异点 -> mutate_data 生成变异取值
    -> mutate_and_save 落盘变体 -> fuzz_api 多线程执行并分类记录
    （success / runerror / runcrash / timeout）。

可选 --oracle 路径（src_old 差分测试）：
    变异代码交给 AsyncLLMDifferentialOracle 做 CPU/CUDA 差分 + LLM 判别。

用法：
    SEED_DIR=... python main.py                # 默认种子目录
    python main.py --lib pytorch               # 用 generate 阶段的种子目录
    python main.py --oracle                    # 差分预言机路径
"""

import ast
import asyncio
import os
import time
from typing import List

from logger import logger
from api_call_transformer import ApiCallTransformer
from mutation_utils import mutate_and_save, mutate_and_diff
from global_config import global_config
import config
from mutation_counter import MutationCounter
from thread_manager import (get_thread_manager, check_resource_before_task,
                            log_resource_status)
from adaptive_executor import AdaptiveExecutor
from memory_optimizer import (get_memory_optimizer, check_memory_before_task,
                              optimize_memory_periodically)
from batch_config import get_batch_config
from llm_oracle import AsyncLLMDifferentialOracle

# 禁用噪音日志
import logging
for _noisy in ("httpx", "openai", "urllib3", "http.client"):
    logging.getLogger(_noisy).setLevel(logging.WARNING)

# 已测试API的记录文件路径
TESTED_API_FILE = global_config.tested_api_path

# 内存缓存
tested_apis_cache = set()


def load_tested_apis():
    """读取已测试API集合"""
    if os.path.exists(TESTED_API_FILE):
        with open(TESTED_API_FILE, 'r', encoding='utf-8') as f:
            return set(line.strip() for line in f if line.strip())
    return set()


def append_tested_apis(api_names):
    """将本批次已测试API追加写入记录文件"""
    os.makedirs(os.path.dirname(TESTED_API_FILE), exist_ok=True)
    with open(TESTED_API_FILE, 'a', encoding='utf-8') as f:
        for api in api_names:
            f.write(f"{api}\n")


def apiFuzz(api_name: str, code: str, output_root: str):
    """DLF_LLM_old 变异方法：AST 变异 + 变体落盘 + fuzz_api 执行。"""
    parsed_code = ast.parse(code)
    transformer = ApiCallTransformer(api_name)
    _ = transformer.visit(parsed_code)

    output_dir = os.path.join(output_root, f"mutated_codes_{global_config.lib_name}",
                              api_name.replace('.', '_'))
    os.makedirs(output_dir, exist_ok=True)
    mutate_and_save(transformer, parsed_code, output_dir)


async def apiFuzz_diff(api_name: str, code: str, oracle, semaphore):
    """差分路径：对单个API的代码进行AST变异并直接调用差分模块。"""
    parsed_code = ast.parse(code)
    transformer = ApiCallTransformer(api_name)
    _ = transformer.visit(parsed_code)
    await mutate_and_diff(transformer, parsed_code, api_name, oracle, semaphore)


def get_py_files_list(root_dir: str):
    """递归获取目录下所有.py文件路径列表"""
    py_files = []
    for base, _, files in os.walk(root_dir):
        if os.path.basename(base) == "mutated_codes_" + global_config.lib_name:
            continue
        for fn in files:
            if not fn.endswith('.py'):
                continue
            py_files.append(os.path.join(base, fn))
    return py_files


def read_py_files_batch(file_paths: List[str], start_idx: int, batch_size: int):
    """按批次读取Python文件，返回 {api_name: code}"""
    py_files_dict = {}
    end_idx = min(start_idx + batch_size, len(file_paths))

    for i in range(start_idx, end_idx):
        file_path = file_paths[i]
        try:
            with open(file_path, 'r', encoding='utf-8') as f:
                content = f.read()
            # 从文件路径中提取API名称
            api_name = os.path.splitext(os.path.basename(file_path))[0]
            py_files_dict[api_name] = content
        except Exception as e:
            logger.warning(f"跳过无法读取的文件: {file_path}, 原因: {e}")

    return py_files_dict


def _run_func_mutation(items: dict, output_root: str):
    """功能变异（变异阶段第二维度）：LLM 大胆枚举 API 功能——核心功能
    触发路径 + 多 API 调用组合，不涉及参数取值组合（参数维度由确定性
    边界变异负责）。物化到首个种子 __c0 的变异目录，由 fused_fuzz 统一
    执行；目录已有 func_*.py 则跳过（幂等）。SF_FUNC_MUTATE=0 关闭。"""
    import fused_fuzz
    import func_mutator
    from step1_help import load_help

    lib = global_config.lib_name
    try:
        helps = load_help(lib)
    except Exception:
        helps = {}                            # lib_name 非标准库名时无 help 可用
    mut_root = os.path.join(output_root, f"mutated_codes_{lib}")
    n_written = n_skipped = 0
    m_written = n_mirror = 0
    mirror_on = getattr(config, "MIRROR_MUTATION", True)
    if mirror_on:
        import mirror_mutator
    for api_name, code in sorted(items.items()):
        out_dir = os.path.join(mut_root, f"{api_name.replace('.', '_')}__c0")
        os.makedirs(out_dir, exist_ok=True)
        if any(fn.startswith("func_") for fn in os.listdir(out_dir)):
            n_func_new = 0                # 幂等：该 API 已物化过功能变体
        else:
            try:
                n_func_new = func_mutator.func_mutate_api(
                    api_name, code, out_dir, global_config.fuzz_result,
                    help_msg=helps.get(api_name, ""))
            except Exception as e:
                logger.error(f"[-] 功能变异失败，跳过 {api_name}: {e}")
                n_func_new = 0
        n_written += n_func_new
        if not n_func_new:
            n_skipped += 1
        # Mirror 风格变异（第三维度）：边界值/类型/形状，与功能变异同目录
        if mirror_on and not any(fn.startswith("m_")
                                 for fn in os.listdir(out_dir)):
            try:
                nm = mirror_mutator.mirror_mutate_api(
                    api_name, code, out_dir, global_config.fuzz_result,
                    framework=lib)
            except Exception as e:
                logger.error(f"[-] Mirror 变异失败，跳过 {api_name}: {e}")
                nm = 0
            m_written += nm
            if not nm:
                n_mirror += 1
    fused_fuzz.wait_all()
    logger.info(f"[func] 功能变异完成: 物化 {n_written} 个变体, "
                f"skipped {n_skipped} 个 API")
    if mirror_on:
        logger.info(f"[mirror] Mirror 变异完成: 物化 {m_written} 个变体, "
                    f"skipped {n_mirror} 个 API")


async def main_async(items: dict, coverage_device: str = "cpu",
                     max_workers: int = 8, use_oracle: bool = False,
                     output_root: str = None):
    lib_name = global_config.lib_name
    os.environ['COVERAGE_FILE'] = os.path.join(global_config.fuzz_result, '.coverage')
    os.makedirs(global_config.fuzz_result, exist_ok=True)
    os.makedirs(os.path.join(global_config.fuzz_result, "tmp"), exist_ok=True)
    output_root = output_root or config.OUTPUT_DIR

    # 初始化线程管理器
    thread_manager = get_thread_manager(max_workers)
    thread_manager.start_monitoring()

    # 初始化内存优化器
    memory_optimizer = get_memory_optimizer()

    # 检查系统资源
    if not check_resource_before_task():
        logger.warning("系统资源不足，建议减少max_workers参数")
        max_workers = min(max_workers, 2)  # 强制减少并发数

    # 检查内存使用
    if not check_memory_before_task():
        logger.warning("内存使用超过限制，尝试清理内存...")
        memory_optimizer.aggressive_memory_cleanup()

        # 再次检查
        if not check_memory_before_task():
            logger.error("内存清理后仍超过限制，程序退出")
            return

    global tested_apis_cache
    tested_apis_cache = load_tested_apis()
    start = time.time()

    counter = MutationCounter.get_instance()
    counter.reset()

    oracle = None
    semaphore = None
    if use_oracle:
        # 创建差分预言机（只在一个设备上收集覆盖率）
        oracle = AsyncLLMDifferentialOracle(max_workers=max_workers, timeout=60,
                                            coverage_on_device=coverage_device)
        semaphore = asyncio.Semaphore(max_workers)

    current_max_workers = max_workers

    # 记录初始资源状态
    log_resource_status()
    try:
        if use_oracle:
            # 差分路径：自适应执行器调度
            tasks = []
            for api_name, source_code in items.items():
                if api_name in tested_apis_cache:
                    continue
                code_norm = source_code.replace('```', '').replace('python', '')

                async def create_task(api_name=api_name, code=code_norm):
                    return await apiFuzz_diff(api_name, code, oracle, semaphore)

                tasks.append(create_task)

            executor = AdaptiveExecutor(
                initial_max_workers=max_workers,
                min_workers=1,
                max_workers=min(max_workers * 2, 8)
            )
            try:
                await executor.execute_tasks(tasks)
            except MemoryError as e:
                logger.error(f"内存不足，停止执行: {e}")
                logger.info("等待内存释放...")
                await asyncio.sleep(30)
            except Exception as e:
                logger.error(f"执行任务时发生异常: {e}")

            append_tested_apis(list(items.keys()))
            logger.info(f"执行完成: {executor.get_status()}")
        else:
            # 默认路径（DLF_LLM_old 变异方法）：串行处理，mutate_and_save
            # 内部融合模式异步提交（fused_fuzz），逐变体模式同步执行。
            for api_name, source_code in items.items():
                if api_name in tested_apis_cache:
                    continue
                code_norm = source_code.replace('```', '').replace('python', '')
                try:
                    apiFuzz(api_name, code_norm, output_root)
                except SyntaxError as e:
                    logger.error(f"[-] 种子代码语法错误: {api_name}: {e}")
                except Exception as e:
                    logger.error(f"[-] Error with failure of fuzz for API {api_name}: {e}")
                finally:
                    logger.info(f"Finished apiFuzz for API: {api_name}")
            # 等待全部融合执行收尾
            import fused_fuzz
            fused_fuzz.wait_all()
            # 功能变异（第二维度，与参数边界变异互补）
            if config.FUNC_MUTATION:
                _run_func_mutation(items, output_root)
            append_tested_apis(list(items.keys()))

        optimize_memory_periodically()

        total_mutations = counter.get_count()
        end = time.time()
        logger.info(f"Total mutations generated: {total_mutations}")
        logger.info(f"=============Time: {end - start}=============")
    finally:
        if oracle is not None:
            await oracle.close()
        # 停止线程管理器监控
        thread_manager.stop_monitoring()
        # 记录最终资源状态
        log_resource_status()


async def process_batch_files(seed_dir: str, coverage_device: str = "cpu",
                              max_workers: int = 8, batch_size: int = None,
                              use_oracle: bool = False):
    """分批处理文件的主函数"""
    # 获取配置
    bconfig = get_batch_config()
    if batch_size is None:
        batch_size = bconfig.get_batch_size()

    # 获取所有文件路径
    logger.info(f"开始扫描种子目录: {seed_dir}")
    all_files = get_py_files_list(seed_dir)
    total_files = len(all_files)
    logger.info(f"找到 {total_files} 个Python文件")

    if total_files == 0:
        logger.warning("没有找到任何Python文件")
        return

    # 计算批次数量
    total_batches = (total_files + batch_size - 1) // batch_size
    logger.info(f"将分 {total_batches} 个批次处理，每批次 {batch_size} 个文件")

    # 统计信息
    total_processed = 0
    total_mutations = 0
    start_time = time.time()

    # 分批处理
    for batch_idx in range(total_batches):
        logger.info(f"开始处理第 {batch_idx + 1}/{total_batches} 批次")

        # 读取当前批次文件
        batch_start = batch_idx * batch_size
        items = read_py_files_batch(all_files, batch_start, batch_size)

        if not items:
            logger.warning(f"第 {batch_idx + 1} 批次没有有效文件，跳过")
            continue

        logger.info(f"第 {batch_idx + 1} 批次加载了 {len(items)} 个文件")

        # 处理当前批次
        try:
            await main_async(items, coverage_device, max_workers,
                             use_oracle=use_oracle)

            # 更新统计信息
            total_processed += len(items)
            counter = MutationCounter.get_instance()
            batch_mutations = counter.get_count()
            total_mutations += batch_mutations

            logger.info(f"第 {batch_idx + 1} 批次完成: 处理了 {len(items)} 个文件, "
                        f"生成了 {batch_mutations} 个变异")

            # 重置计数器为下一批次准备
            counter.reset()
            # 批次间内存清理
            memory_optimizer = get_memory_optimizer()
            memory_optimizer.optimize_memory()

            # 检查内存使用情况
            usage = memory_optimizer.get_memory_usage()
            logger.info(f"当前内存使用: {usage['rss_mb']:.1f}MB")

            # 如果内存使用过高，等待一段时间
            if bconfig.should_cleanup_memory(usage['rss_mb']):
                logger.warning("内存使用较高，等待内存释放...")
                await asyncio.sleep(bconfig.get_batch_wait_time())

        except Exception as e:
            logger.error(f"第 {batch_idx + 1} 批次处理失败: {e}")
            continue

    # 最终统计
    end_time = time.time()
    total_time = end_time - start_time

    logger.info("所有批次处理完成!")
    logger.info(f"总处理文件数: {total_processed}/{total_files}")
    logger.info(f"总生成变异数: {total_mutations}")
    logger.info(f"总耗时: {total_time:.2f}秒")
    logger.info(f"平均每文件耗时: {total_time/total_processed:.2f}秒"
                if total_processed > 0 else "无文件处理")


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description="AST 变异测试入口")
    ap.add_argument("--lib", choices=["pytorch", "tensorflow"], default=None,
                    help="使用该库 generate 阶段的种子代码目录")
    ap.add_argument("--seed-dir", default=os.environ.get('SEED_DIR'),
                    help="种子代码目录（默认 SEED_DIR 环境变量或 generate 输出）")
    ap.add_argument("--oracle", action="store_true",
                    help="使用 LLM 差分预言机路径（默认为 DLF_LLM_old 文件式变异测试）")
    args = ap.parse_args()

    # 种子目录：优先 --seed-dir / SEED_DIR；否则用 generate 阶段输出
    seed_dir = args.seed_dir or (config.SEED_CODE_DIR if args.lib else None)
    if seed_dir is None:
        seed_dir = config.SEED_CODE_DIR
    print(f"种子目录: {seed_dir}")

    # 覆盖率仅收集一个设备（cpu/cuda），默认cpu
    coverage_device = os.environ.get('COVERAGE_DEVICE', 'cpu')
    max_workers = int(os.environ.get('MAX_WORKERS', '5'))

    # 获取批次配置
    bconfig = get_batch_config()
    batch_size = bconfig.get_batch_size()

    print(f"模式: {'LLM差分预言机' if args.oracle else 'DLF_LLM_old 文件式变异测试'}")
    print(f"覆盖率设备: {coverage_device}, 并发数: {max_workers}, 批次大小: {batch_size}")
    print(f"内存限制: {bconfig.max_memory_gb}GB, "
          f"清理阈值: {bconfig.memory_cleanup_threshold}GB")

    asyncio.run(process_batch_files(seed_dir, coverage_device, max_workers,
                                    batch_size, use_oracle=args.oracle))
