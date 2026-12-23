"""
全局配置：工作目录（GlobalConfig）+ LLM 端点与客户端（chat 系列函数）。

合并自 src_old/global_config.py（fuzz 工作目录与 chat_* 客户端）与
SF/main/config.py 的 ENDPOINTS（语义提取/分解使用的 qwen_80b 端点）。
客户端构造是惰性的——import 本模块不会发起网络请求。
"""

import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor, TimeoutError as FutureTimeoutError

import httpx
from openai import OpenAI

import companion

# ============================================================================
# fuzz 工作目录（GlobalConfig，来自 src_old）
# ============================================================================
class GlobalConfig:
    _instance = None

    @classmethod
    def get_instance(cls):
        if cls._instance is None:
            cls._instance = cls()
        return cls._instance

    def __init__(self):
        self.lib_name = "torch2"
        self.work_dir = os.path.join(
            os.path.dirname(os.path.abspath(__file__)), "output", "fuzz")
        self.log_path = os.path.join(self.work_dir, "log")
        self.tested_api_path = os.path.join(
            self.work_dir, f"log/{self.lib_name}/tested_apis_{self.lib_name}.txt")
        self.output_dir = os.path.join(self.work_dir, f"mutated_codes_{self.lib_name}")
        self.fuzz_result = os.path.join(self.work_dir, f"result/{self.lib_name}_single")

        self.validate_directories()

    def validate_directories(self):
        directories_to_check = [
            os.path.join(self.work_dir, f"log/{self.lib_name}"),
            self.log_path,
            self.output_dir,
            self.fuzz_result,
            os.path.join(self.fuzz_result, "tmp")
        ]
        for path in directories_to_check:
            if not os.path.exists(path):
                os.makedirs(path, exist_ok=True)


global_config = GlobalConfig.get_instance()

# ============================================================================
# LLM 端点定义（语义名 -> 连接参数）
#   qwen_80b    : qwen3-next-80b-a3b-instruct — 文档分析 / 语义提取 / 分解
#   qwen_coder  : qwen3-coder-next — 代码生成 / 修复 / 结构化输出
#   legacy 245/248 客户端保留给 src_old 的 chat/chat_1/chat_2 调用方。
# ============================================================================
ENDPOINTS = {
    "qwen_80b": {
        "api_key": "sk-REDACTED",
        "base_url": "http://127.0.0.1:30001/v1",
        "model": "qwen3-next-80b-a3b-instruct",
        "timeout": 60,
        "max_retries": 1,
        "max_tokens": 2048,
    },
    "qwen_coder_a": {
        "api_key": "sk-REDACTED",
        "base_url": "http://127.0.0.1:30001/v1",
        "model": "qwen3-coder-next",
        "timeout": 60,
        "max_retries": 1,
        "max_tokens": 2048,
    },
    "qwen_coder_b": {
        "api_key": "sk-REDACTED",
        "base_url": "http://127.0.0.1:30001/v1",
        "model": "qwen3-coder-next",
        "timeout": 60,
        "max_retries": 1,
        "max_tokens": 2048,
    },
    # LLM_abl（2026-11-19）：DeepSeek-v4-flash（非思考，实测默认
    # reasoning=0）直生测试代码，替代分解重组 + 边界变异。
    "deepseek_flash": {
        "api_key": "sk-REDACTED",
        "base_url": "http://127.0.0.1:30001/v1",
        "model": "deepseek-v4-flash-0731",
        "timeout": 240,
        "max_retries": 1,
        "max_tokens": 4096,
    },
}

_clients = {}
_clients_lock = threading.Lock()


def get_endpoint_client(endpoint: str) -> OpenAI:
    """惰性创建并缓存某端点的 OpenAI 客户端。"""
    with _clients_lock:
        if endpoint not in _clients:
            cfg = ENDPOINTS[endpoint]
            # 2026-11-18 修复（oneflow 腿 func2 永久挂起事故）：
            # one-hub 网关会静默断开空闲 keep-alive 连接，httpx 连接池
            # 复用到"死"连接后请求写入黑洞、读永远等不到响应头，且
            # 客户端超时未生效。禁用 keep-alive 复用（每请求新连接）
            # 并显式强制连接/读超时。
            _http = httpx.Client(
                timeout=httpx.Timeout(cfg["timeout"], connect=30.0),
                limits=httpx.Limits(max_keepalive_connections=0,
                                    max_connections=32),
            )
            _clients[endpoint] = OpenAI(
                api_key=cfg["api_key"],
                base_url=cfg["base_url"],
                timeout=cfg["timeout"],
                max_retries=cfg["max_retries"],
                http_client=_http,
            )
        return _clients[endpoint]


def chat_endpoint(endpoint: str, messages: list, timeout: int = None,
                  max_tokens: int = None, temperature: float = None,
                  step: str = "") -> str:
    """按语义端点名调用 chat；失败返回空串（不抛异常）。

    step：调用方阶段标识（伴随监测按它把 token 归组到流水线阶段）。

    2026-11-18（oneflow 腿 func2 永久挂起事故，第二次修复）：
    禁用 keep-alive 后请求仍挂死 30+ 分钟，SDK/httpx 读超时未触发
    —— 疑似网关以周期性小包保活连接，使"字节间隔读超时"不断重置。
    因此改用线程池线程级硬截止：到点主线程 close 掉该请求的 httpx
    client，卡住的线程立即抛错退出（无泄漏、无僵尸连接）。
    每请求独立 client（keep-alive 已关 = 每请求新连接，成本不变）。
    """
    cfg = ENDPOINTS[endpoint]
    hard = timeout or cfg["timeout"]
    t0 = time.time()

    _http = httpx.Client(
        timeout=httpx.Timeout(hard, connect=min(30.0, float(hard))),
        limits=httpx.Limits(max_keepalive_connections=0, max_connections=32))

    def _call():
        _c = OpenAI(api_key=cfg["api_key"], base_url=cfg["base_url"],
                    timeout=hard, max_retries=cfg["max_retries"],
                    http_client=_http)
        return _c.chat.completions.create(
            model=cfg["model"], messages=messages, stream=False,
            timeout=hard, max_tokens=max_tokens or cfg["max_tokens"],
            temperature=temperature)

    # 不 shutdown(wait)：超时时卡住的线程由 _http.close() 解阻后自行退出
    _ex = ThreadPoolExecutor(max_workers=1)
    _fut = _ex.submit(_call)
    response = None
    try:
        try:
            response = _fut.result(timeout=hard)
        except FutureTimeoutError:
            print(f"[ERROR] chat_endpoint({endpoint}) 硬超时 {hard}s，放弃该请求",
                  flush=True)
        except Exception as e:
            print(f"[ERROR] chat_endpoint({endpoint}) 失败: {e}", flush=True)
        if companion.companion_dir():
            companion.record_tokens(
                endpoint, step=step,
                prompt_tokens=0 if response is None
                else getattr(getattr(response, "usage", None), "prompt_tokens", 0),
                completion_tokens=0 if response is None
                else getattr(getattr(response, "usage", None), "completion_tokens", 0),
                seconds=time.time() - t0, failed=response is None)
        if response is None:
            return ""
        return response.choices[0].message.content or ""
    finally:
        try:
            _http.close()
        except Exception:
            pass


# ============================================================================
# 通用 chat 客户端（来自 src_old：245 / 248 服务器）
# ============================================================================
client = OpenAI(
    api_key="sk-REDACTED",
    base_url="http://127.0.0.1:20003/v1",
    timeout=30,
    max_retries=1
)

client_ = OpenAI(
    api_key="sk-REDACTED",
    base_url="http://127.0.0.1:30000/v1",
    timeout=30,
    max_retries=1
)

client_1 = OpenAI(
    api_key="sk-REDACTED",
    base_url="http://127.0.0.1:30000/v1",
    timeout=30,
    max_retries=1
)

client_2 = OpenAI(
    api_key="sk-REDACTED",
    base_url="http://127.0.0.1:30000/v1",
    timeout=30,
    max_retries=1
)


def chat_with_timeout(client_obj, messages, model, timeout=60):
    """线程池实现超时控制的 chat 调用。"""
    def _call():
        try:
            response = client_obj.chat.completions.create(
                model=model,
                messages=messages,
                stream=False,
                timeout=25,
                max_tokens=2048
            )
            return response.choices[0].message.content
        except Exception as e:
            return f"__ERROR__: {e}"

    with ThreadPoolExecutor(max_workers=1) as executor:
        future = executor.submit(_call)
        try:
            result = future.result(timeout=timeout)
            if result.startswith("__ERROR__"):
                print(f"[ERROR] chat失败: {result}")
                return ""
            return result
        except FutureTimeoutError:
            print(f"[WARNING] chat 超时（{timeout}秒）")
            return ""


def chat(messages, output_format=None):
    return chat_with_timeout(client, messages, "Qwen2.5-Coder-7B-Instruct", timeout=60)


def chat_(messages, output_format=None):
    return chat_with_timeout(client_, messages, "qwen3-coder-next", timeout=60)


def chat_1(messages, output_format=None):
    return chat_with_timeout(client_1, messages, "qwen3-coder-next", timeout=60)


def chat_2(messages, output_format=None):
    return chat_with_timeout(client_2, messages, "qwen3-coder-next", timeout=60)
