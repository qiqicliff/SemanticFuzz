"""
变异代码执行器（DLF_LLM_old 方法）：多线程运行变体脚本并分类记录结果。

结果分类（写入 torch_output_dir）：
    success.txt   正常退出
    runerror.txt  非常规错误码（非 -1/1）
    runcrash.txt  正常退出码之外的 crash（非 0 且非 -1/1）
    timeout.txt   超时（> FUZZ_TIMEOUT 秒，默认 100s）

并发控制：全局信号量限制同时执行的变体进程数（config.FUZZ_MAX_WORKERS，
默认 8）。无界并行会让数十个进程同时导入 torch/tensorflow，造成 CPU 争抢
与伪超时；限流后吞吐更稳，伪超时基本消失。
"""

import subprocess
import os
import threading
import logging

import config

# 配置日志
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

threads = []

# 跨 apiFuzz 调用共享的并发闸门
_SEM = None
_SEM_LOCK = threading.Lock()


def _fuzz_semaphore():
    """惰性初始化并返回全局并发信号量（容量 config.FUZZ_MAX_WORKERS）。"""
    global _SEM
    if _SEM is None:
        with _SEM_LOCK:
            if _SEM is None:
                _SEM = threading.BoundedSemaphore(config.FUZZ_MAX_WORKERS)
    return _SEM


def dump_data(content, file_name, mode="w"):
    """确保目录存在后追加写入一行。

    content 中的换行会破坏"一行一记录"的分类文件格式（下游按行统计），
    统一转义为字面 \\n。
    """
    content = content.replace("\r", " ").replace("\n", "\\n")
    dir_name = os.path.dirname(file_name)
    if not os.path.exists(dir_name):
        os.makedirs(dir_name)
    with open(file_name, "a" if mode == "a" else mode) as f:
        f.write(content + "\n")


def execute_script(py_file_path, torch_output_dir):
    """执行单个变体脚本并按结果分类记录（受全局并发闸门限制）。"""
    sem = _fuzz_semaphore()
    sem.acquire()
    try:
        try:
            # 解释器可配置（config.FUZZ_PYTHON，默认 FreeFuzz 环境以支持 torch/tf）
            res = subprocess.run([config.FUZZ_PYTHON, py_file_path], check=True,
                                 timeout=config.FUZZ_TIMEOUT,
                                 stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                                 env=config.child_thread_env())
        except subprocess.TimeoutExpired:
            error_detail = "Timeout"
            logging.error(f"{error_detail}: {py_file_path}")
            dump_data(f"{os.path.abspath(py_file_path)}{{{error_detail}}}",
                      os.path.join(torch_output_dir, "timeout.txt"), "a")
        except subprocess.CalledProcessError as e:
            if e.returncode not in [-1, 1]:
                error_detail = f"Error: returned {e.returncode}"
                logging.error(f"{error_detail}: {py_file_path}")
                dump_data(f"{os.path.abspath(py_file_path)}{{{error_detail}}}",
                          os.path.join(torch_output_dir, "runerror.txt"), "a")
        else:
            if res.returncode != 0:
                if res.returncode not in [-1, 1]:
                    error_detail = f"Crash: returned {res.returncode}"
                    logging.error(f"{error_detail}: {py_file_path}")
                    dump_data(f"{os.path.abspath(py_file_path)}{{{error_detail}}}",
                              os.path.join(torch_output_dir, "runcrash.txt"), "a")
            else:
                logging.info(f"Success: {py_file_path}")
                dump_data(f"{os.path.abspath(py_file_path)}{{Success}}",
                          os.path.join(torch_output_dir, "success.txt"), "a")
    finally:
        sem.release()


def fuzz_api(torch_output_dir, py_files):
    """为每个变体脚本启动一个执行线程，全部结束后返回。"""
    for py_file in py_files:
        thread = threading.Thread(target=execute_script, args=(py_file, torch_output_dir))
        threads.append(thread)
        thread.start()

    for thread in threads:
        thread.join()
    threads.clear()
