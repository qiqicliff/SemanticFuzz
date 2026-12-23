"""统一进度显示（tqdm）：阶段进度 + 实时 token/覆盖率/样本数。

设计：
  * 每条实验腿一个 ``LiveProgress``（driver 进程内），方法在关键循环里
    ``begin_phase/update/set_n``；
  * 后台 ticker 每 2s 读取 ``progress.json`` / ``stats_live.json``，把
    token、coverage、已测样本数、当前阶段写进 tqdm postfix —— 因此即使
    当前操作是一次很长的子进程（覆盖率回放/LLM 批量调用），进度条也会
    持续刷新；
  * 没有 tqdm（如 tf_e 环境）时退化为每 10s 打印一行的纯文本进度，不影响
    任何方法逻辑；
  * tqdm 输出到 stdout（后台 nohup 运行时可在日志里 tail 到）。
"""

import json
import os
import sys
import threading
import time

try:                                    # tqdm 只在编排环境保证存在
    from tqdm import tqdm
except Exception:                       # pragma: no cover
    tqdm = None


def _load(path):
    try:
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return {}


def _fmt_int(n):
    n = int(n or 0)
    if n >= 1_000_000_000:
        return f"{n / 1e9:.2f}B"
    if n >= 1_000_000:
        return f"{n / 1e6:.2f}M"
    if n >= 1_000:
        return f"{n / 1e3:.1f}k"
    return str(n)


class LiveProgress:
    def __init__(self, leg_dir, total=None, desc="r2", disable=False,
                 tick_s=2.0):
        self.leg_dir = leg_dir
        self.total = total or 0
        self.desc = desc
        self.t0 = time.time()
        self._lock = threading.RLock()
        self._stop = threading.Event()
        self._n = 0
        self._phase = desc
        self._sample_fn = None
        self._last_text = 0.0
        self._last_close = False
        self.bar = None
        if tqdm is not None and not disable:
            try:
                self.bar = tqdm(
                    total=self.total, desc=desc, file=sys.stdout,
                    dynamic_ncols=True, mininterval=1.0, leave=True,
                    smoothing=0.1, ncols=0)
            except Exception:
                self.bar = None
        self._thread = threading.Thread(target=self._tick, daemon=True,
                                        name="r2-progress")
        self._thread.start()

    # ------------------------------------------------------------------
    # 方法侧接口
    # ------------------------------------------------------------------
    def begin_phase(self, desc, total=None, unit="it"):
        with self._lock:
            self.desc = desc
            self._phase = desc
            self.total = int(total or 0)
            self._n = 0
            if self.bar is not None:
                try:
                    self.bar.reset(total=self.total)
                    self.bar.set_description(desc, refresh=False)
                    self.bar.set_postfix_str("", refresh=False)
                    self.bar.refresh()
                except Exception:
                    pass

    def update(self, delta=1):
        with self._lock:
            self._n = max(0, self._n + int(delta))
            if self.bar is not None:
                try:
                    self.bar.update(int(delta))
                except Exception:
                    pass

    def set_n(self, n):
        n = max(0, int(n or 0))
        with self._lock:
            delta = n - self._n
            if delta == 0:
                return
            self._n = n
            if self.bar is not None:
                try:
                    self.bar.update(delta)
                except Exception:
                    pass

    def set_sample_fn(self, fn):
        """注册"当前已完成样本数"读取函数（ticker 每秒调用）。"""
        self._sample_fn = fn

    def note(self, text):
        """一次性信息（如阶段切换），写到进度条上方。"""
        if self.bar is not None:
            try:
                self.bar.write(f"[r2] {text}")
            except Exception:
                print(f"[r2] {text}", flush=True)
        else:
            print(f"[r2] {text}", flush=True)

    # ------------------------------------------------------------------
    # ticker
    # ------------------------------------------------------------------
    def _postfix(self):
        stats = _load(os.path.join(self.leg_dir, "stats_live.json"))
        prog = _load(os.path.join(self.leg_dir, "progress.json"))
        tok = (stats.get("tokens") or {}).get("total") or 0
        cov = stats.get("coverage") or {}
        cov_pct = cov.get("percent")
        cov_lines = cov.get("covered_lines")
        stages = (prog.get("stages") or {})
        stage_txt = "/".join(f"{k}:{v.get('done', 0)}"
                             for k, v in sorted(stages.items())[-2:])
        samples = stats.get("tested_samples")
        if samples is None:
            samples = prog.get("samples_done")
        if samples is None:
            samples = self._n
        phase = prog.get("phase") or self._phase
        parts = [f"tok={_fmt_int(tok)}"]
        if cov_pct is not None:
            parts.append(f"cov={cov_pct}%/{_fmt_int(cov_lines)}L")
        else:
            parts.append("cov=...")
        parts.append(f"samples={_fmt_int(samples)}")
        if prog.get("prompts_total"):
            parts.append(f"prompts={prog.get('prompts_done', 0)}/"
                         f"{prog.get('prompts_total')}")
        elif prog.get("apis_planned") and prog.get("apis_done") is not None:
            parts.append(f"api={prog.get('apis_done')}/"
                         f"{prog.get('apis_planned')}")
        if stage_txt:
            parts.append(stage_txt)
        if phase:
            parts.append(str(phase)[:28])
        return " ".join(parts)

    def refresh(self, force=False):
        if self._last_close:
            return
        text = self._postfix()
        if self.bar is not None:
            try:
                self.bar.set_postfix_str(text, refresh=True)
            except Exception:
                pass
        else:
            now = time.time()
            if force or now - self._last_text >= 10:
                self._last_text = now
                print(f"[progress] {self.desc} {self._n}/{self.total} {text}",
                      flush=True)

    def _tick(self):
        while not self._stop.wait(2.0):
            if self._sample_fn is not None:
                try:
                    self.set_n(self._sample_fn())
                except Exception:
                    pass
            try:
                self.refresh()
            except Exception:
                pass

    def close(self):
        if self._last_close:
            return
        self._last_close = True
        self._stop.set()
        try:
            self.refresh(force=True)
        except Exception:
            pass
        if self.bar is not None:
            try:
                self.bar.close()
            except Exception:
                pass
