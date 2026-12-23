"""r2 LLM 网关：全局限流 + max_tokens 钳制 + 熔断/健康看门狗。

背景：DFuzz PT(12 线程) + DFuzz TF(6 分片) + MirrorFuzz TF(6 分片) 同时打
统一后端时合计 24 路并发长请求，曾把 vLLM 打到调度器挂死（前端 /v1/models
正常、推理对所有客户端 60s+ 无响应，零负载下也无法恢复）。

本网关是所有方法的唯一 LLM 出口：
  * 全局并发预算（信号量，默认 12），超出的请求排队等待；
  * 所有 /chat/completions 请求钳制 max_tokens（缺省补 2048、超限降 2048）；
  * 健康看门狗：周期性发真实推理探测，连续失败 → 熔断（暂存新请求，
    不再向挂死的后端堆连接），探测恢复自动放行；
  * 转发阶段连续读超时也会触发熔断。

用法：python -c "from r2core import llm_proxy; llm_proxy.main()"
      （一般不手动跑：r2methods 的 DFuzz/MirrorFuzz 驱动和 multi 会自动拉起）
"""

import argparse
import json
import os
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

R2 = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if R2 not in sys.path:
    sys.path.insert(0, R2)

from r2core import config  # noqa: E402

LOG_LOCK = threading.Lock()


def log(msg):
    with LOG_LOCK:
        print(f"[{time.strftime('%F %T')}] {msg}", flush=True)


class Gateway:
    def __init__(self, upstream, port, max_conc, max_tok, probe_int,
                 probe_to, breaker_n, hold_max, fwd_to, model):
        self.upstream = upstream.rstrip("/")
        self.port = port
        self.max_conc = max_conc
        self.max_tok = max_tok
        self.max_tokens = max_tok
        self.probe_int = probe_int
        self.probe_to = probe_to
        self.breaker_n = breaker_n
        self.hold_max = hold_max
        self.fwd_to = fwd_to
        self.model = model
        self.sem = threading.BoundedSemaphore(max_conc)
        self.lock = threading.Lock()
        self.healthy = False
        self.consec_fail = 0
        self.in_flight = 0
        self.served = 0
        self.rejected = 0

    # ---- 状态 ----
    def breaker_open(self):
        with self.lock:
            return self.consec_fail >= self.breaker_n

    def record_success(self):
        with self.lock:
            self.consec_fail = 0
            was = self.consec_fail
            self.healthy = True
        return was

    def record_fail(self):
        with self.lock:
            self.consec_fail += 1
            n = self.consec_fail
            self.healthy = False
        return n

    def snapshot(self):
        with self.lock:
            return {"healthy": self.healthy,
                    "consec_fail": self.consec_fail,
                    "breaker": "OPEN" if self.consec_fail >= self.breaker_n
                               else "closed",
                    "in_flight": self.in_flight,
                    "served": self.served, "rejected": self.rejected,
                    "upstream": self.upstream}

    # ---- 健康探测：真实推理请求（不是 /models）----
    def probe_once(self):
        body = json.dumps({"model": self.model, "max_tokens": 1,
                           "messages": [{"role": "user", "content": "ping"}]}
                          ).encode()
        req = urllib.request.Request(
            self.upstream + "/v1/chat/completions", data=body,
            headers={"Content-Type": "application/json",
                     "Authorization": "Bearer probe"},
            method="POST")
        try:
            urllib.request.urlopen(req, timeout=self.probe_to)
            return True
        except urllib.error.HTTPError as e:
            # 4xx（除 429/5xx）说明推理通路在应答，不算挂
            return e.code not in (429, 500, 502, 503, 504)
        except Exception:  # noqa: BLE001
            return False

    def probe_loop(self):
        while True:
            ok = self.probe_once()
            n = self.record_success() if ok else self.record_fail()
            state = self.snapshot()
            log(f"probe {'OK' if ok else 'FAIL'} consec_fail={n} "
                f"breaker={state['breaker']}")
            time.sleep(self.probe_int)

    # ---- 请求处理 ----
    def wait_channel(self):
        """熔断/排队等待；返回 False 表示等超时应快速失败。"""
        deadline = time.time() + self.hold_max
        while self.breaker_open():
            if time.time() > deadline:
                return False
            time.sleep(2)
        if not self.sem.acquire(timeout=1800):
            return False
        with self.lock:
            self.in_flight += 1
        return True

    def release(self):
        with self.lock:
            self.in_flight -= 1
        try:
            self.sem.release()
        except ValueError:
            pass

    def forward(self, path, body, headers):
        req = urllib.request.Request(self.upstream + path, data=body,
                                     headers=headers, method="POST")
        try:
            resp = urllib.request.urlopen(req, timeout=self.fwd_to)
            return resp.status, resp.read(), resp.headers.get(
                "Content-Type", "application/json"), True
        except urllib.error.HTTPError as e:
            return e.code, e.read(), e.headers.get(
                "Content-Type", "application/json"), True
        except Exception as e:  # noqa: BLE001
            log(f"upstream 转发异常: {type(e).__name__}: {str(e)[:120]}")
            return 504, b'{"error":"upstream timeout/hang"}', \
                "application/json", False


GW = None


def make_handler(gw):
    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, fmt, *args):  # 静默默认访问日志
            pass

        def _send(self, code, body, ctype="application/json"):
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            try:
                self.wfile.write(body)
            except (BrokenPipeError, ConnectionResetError):
                pass

        def do_GET(self):
            if self.path == "/health":
                body = json.dumps(gw.snapshot(), ensure_ascii=False).encode()
                self._send(200, body)
                return
            # 其余 GET 透传（不占并发预算）
            try:
                resp = urllib.request.urlopen(
                    gw.upstream + self.path, timeout=30)
                self._send(resp.status, resp.read(), resp.headers.get(
                    "Content-Type", "application/json"))
            except urllib.error.HTTPError as e:
                self._send(e.code, e.read())
            except Exception:  # noqa: BLE001
                self._send(502, b'{"error":"upstream unreachable"}')

        def do_POST(self):
            try:
                n = int(self.headers.get("Content-Length", 0))
                body = self.rfile.read(n)
            except Exception:  # noqa: BLE001
                body = b""
            headers = {"Content-Type": self.headers.get(
                "Content-Type", "application/json")}
            # 统一改写为真实 key：客户端（MirrorFuzz/DFuzz/测试）无需各自持有
            headers["Authorization"] = "Bearer " + config.LLM.get("api_key", "")

            is_chat = self.path.rstrip("/").endswith("/chat/completions")
            if is_chat:
                try:
                    obj = json.loads(body) if body else {}
                except Exception:  # noqa: BLE001
                    obj = {}
                # ① max_tokens 钳制（MirrorFuzz 原版请求没有上限）
                mt = obj.get("max_tokens")
                obj["max_tokens"] = self.max_tokens if not isinstance(
                    mt, int) else min(mt, self.max_tokens)
                body = json.dumps(obj).encode()

            # ② 熔断/排队
            if not gw.wait_channel():
                with gw.lock:
                    gw.rejected += 1
                self._send(503, b'{"error":"llm gateway: breaker open / '
                                b'queue timeout, retry later"}')
                return

            # ③ 转发
            code, data, ctype, ok = gw.forward(self.path, body, headers)
            gw.release()
            with gw.lock:
                gw.served += 1
            if not ok:
                n = gw.record_fail()
                log(f"forward fail consec={n}")
            else:
                gw.record_success()
            self._send(code, data, ctype)

        max_tokens = 2048  # 类属性占位；实际由 make_handler 注入

    Handler.max_tokens = gw.max_tok
    return Handler


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int,
                    default=int(os.environ.get(
                        "LLM_PROXY_PORT",
                        config.LLM_PROXY.get("port", 30002))))
    ap.add_argument("--max-conc", type=int, default=int(os.environ.get(
        "LLM_PROXY_MAX_CONC",
        config.LLM_PROXY.get("max_concurrency", 12))))
    ap.add_argument("--max-tokens", type=int, default=int(os.environ.get(
        "LLM_PROXY_MAX_TOKENS", config.LLM_PROXY.get("max_tokens", 2048))))
    ap.add_argument("--probe-int", type=int, default=int(os.environ.get(
        "LLM_PROXY_PROBE_INTERVAL",
        config.LLM_PROXY.get("probe_interval_s", 60))))
    ap.add_argument("--probe-to", type=int, default=int(os.environ.get(
        "LLM_PROXY_PROBE_TIMEOUT", config.LLM_PROXY.get("probe_timeout_s", 30))))
    ap.add_argument("--breaker-n", type=int, default=int(os.environ.get(
        "LLM_PROXY_BREAKER_N", config.LLM_PROXY.get("breaker_after_fails", 3))))
    ap.add_argument("--hold-max", type=int, default=int(os.environ.get(
        "LLM_PROXY_HOLD_MAX", config.LLM_PROXY.get("hold_max_s", 3600))))
    ap.add_argument("--fwd-to", type=int, default=int(os.environ.get(
        "LLM_PROXY_FORWARD_TO",
        config.LLM_PROXY.get("forward_timeout_s", 600))))
    ap.add_argument("--upstream", default=os.environ.get(
        "LLM_PROXY_UPSTREAM",
        config.LLM.get("base_url", "http://127.0.0.1:30001/v1")
        .rstrip("/").removesuffix("/v1")))
    a = ap.parse_args()

    global GW
    GW = Gateway(a.upstream, a.port, a.max_conc, a.max_tokens, a.probe_int,
                 a.probe_to, a.breaker_n, a.hold_max, a.fwd_to,
                 config.LLM.get("model", "qwen3-next-80b-a3b-instruct"))
    log(f"LLM gateway 上游={GW.upstream} 端口={GW.port} "
        f"并发={GW.max_conc} max_tokens={GW.max_tokens} "
        f"探测={GW.probe_int}s/{GW.probe_to}s 熔断阈值={GW.breaker_n}")
    threading.Thread(target=GW.probe_loop, daemon=True).start()
    srv = ThreadingHTTPServer(("127.0.0.1", GW.port), make_handler(GW))
    srv.daemon_threads = True
    srv.serve_forever()


def ensure_running(work_root=None, overrides=None):
    """确保网关进程存活（幂等）；由需要 LLM 的驱动/multi 调用。"""
    port = int(config.get("llm_proxy_port", overrides)
               or config.LLM_PROXY["port"])
    health = f"http://127.0.0.1:{port}/health"
    try:
        urllib.request.urlopen(health, timeout=2)
        return True
    except Exception:  # noqa: BLE001
        pass
    work_root = work_root or os.path.join(R2, "work")
    log_dir = os.path.join(work_root, "logs")
    os.makedirs(log_dir, exist_ok=True)
    log_path = os.path.join(log_dir, "llm_proxy.log")
    env = dict(os.environ)
    env["PYTHONUNBUFFERED"] = "1"
    code = (f"import sys; sys.path.insert(0, {R2!r}); "
            f"from r2core import llm_proxy; llm_proxy.main()")
    p = subprocess.Popen([sys.executable, "-c", code], env=env,
                         stdout=open(log_path, "ab"), stderr=subprocess.STDOUT,
                         start_new_session=True)
    for _ in range(40):
        try:
            urllib.request.urlopen(health, timeout=2)
            return True
        except Exception:  # noqa: BLE001
            if p.poll() is not None:
                break
            time.sleep(0.5)
    return False
