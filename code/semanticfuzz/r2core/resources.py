"""资源探测与并发规划：按服务器当前可用内存/显存动态决定并发数。

设计目标：
  * 其他方法（TitanFuzz/FreeFuzz/MirrorFuzz/DFuzz/覆盖率回放）尽量并行，
    把单 API 串行的墙钟时间压下来；
  * SF 是本文方法，保持较低并发（变异 4 + LLM 8），避免和监控/覆盖率抢资源；
  * 只使用"当前真正空闲"的资源：显存按 nvidia-smi free 计算，内存按
    MemAvailable 的 80% 计算，绝不按机器总容量拍脑袋；
  * 所有决定写进日志/result.json（plan 字符串），保证可解释、可复现。
"""

import os
import subprocess

from . import config
from .util import mem_available_mb


def cpu_count():
    return os.cpu_count() or 8


def mem_budget_mb(fraction=0.80):
    """可动用的内存预算（留 20% 余量给系统/其他租户）。"""
    return int(mem_available_mb() * fraction)


def gpu_inventory():
    """返回 [{index,total_mb,used_mb,free_mb}]；nvidia-smi 不可用时为空。"""
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=index,memory.total,memory.used",
             "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=8).stdout
    except Exception:
        return []
    gpus = []
    for line in out.splitlines():
        parts = [x.strip() for x in line.split(",")]
        if len(parts) < 3:
            continue
        try:
            idx, total, used = int(parts[0]), int(parts[1]), int(parts[2])
        except ValueError:
            continue
        gpus.append({"index": idx, "total_mb": total, "used_mb": used,
                     "free_mb": max(0, total - used)})
    return gpus


def gpu_slots(need_mb, max_per_gpu=2, cap=16):
    """按空闲显存分配槽位；一个槽位 = 一个可承载模型实例的 GPU。

    显存空闲 21GB 的 24GB 卡可以放 2 个 8.5GB 实例；11GB 卡通常只放 1 个。
    """
    gpus = sorted(gpu_inventory(), key=lambda g: -g["free_mb"])
    slots = []
    for g in gpus:
        n = min(max_per_gpu, int(g["free_mb"] // max(1, need_mb)))
        slots.extend([g["index"]] * n)
        if len(slots) >= cap:
            break
    return slots[:cap]


def gpu_summary():
    inv = gpu_inventory()
    if not inv:
        return "GPU: 不可用/无 nvidia-smi"
    return "GPU free(MB): " + ", ".join(
        f"{g['index']}={g['free_mb']}" for g in inv)


# ---------------------------------------------------------------------------
# 各方法的并发规划
# ---------------------------------------------------------------------------
def titanfuzz_plan(ov):
    """TitanFuzz：每 worker 加载 incoder-1B（~8.5GB 显存 / ~10GB 内存）。"""
    explicit = str(config.get("titanfuzz_gpus", ov) or "auto")
    cap = int(config.get("titanfuzz_worker_cap", ov))
    per_ram = int(config.get("titanfuzz_ram_per_worker_mb", ov))
    ram_slots = max(1, mem_budget_mb() // max(1, per_ram))
    if explicit.lower() not in ("", "auto"):
        slots = [int(x) for x in explicit.split(",") if x.strip()]
        slots = slots[:cap]
    else:
        if (int(config.get("titanfuzz_fp16", ov))
                and "titanfuzz_gpu_mem_mb" not in ov):
            need = int(config.get("titanfuzz_gpu_mem_mb_fp16", ov))
        else:
            need = int(config.get("titanfuzz_gpu_mem_mb", ov))
        slots = gpu_slots(need, int(config.get("titanfuzz_max_per_gpu", ov)),
                          cap)
    explicit_w = int(config.get("titanfuzz_workers", ov) or 0)
    workers = explicit_w if explicit_w > 0 else min(len(slots), ram_slots, cap)
    # 显式 workers 也不能超过实际可分配的 GPU 槽位，否则会多个进程挤一张卡
    workers = max(0, min(workers, len(slots)))
    slots = slots[:workers]
    plan = (f"titanfuzz plan: workers={workers} gpus={slots or '-'} "
            f"(ram_slots={ram_slots} cap={cap}); {gpu_summary()}")
    return slots, workers, plan


def freefuzz_plan(ov):
    """FreeFuzz：每 worker 一个 API 进程（RSS 4~16GB，原配置 1000 次/API）。"""
    explicit_w = int(config.get("freefuzz_workers", ov) or 0)
    cap = int(config.get("freefuzz_worker_cap", ov))
    per_ram = int(config.get("freefuzz_ram_per_worker_mb", ov))
    auto = min(cap, max(1, mem_budget_mb() // max(1, per_ram)),
               max(1, cpu_count() // 4))
    workers = explicit_w if explicit_w > 0 else auto
    gpus_cfg = str(config.get("freefuzz_gpus", ov) or "auto")
    if gpus_cfg.lower() in ("", "auto"):
        inv = [g for g in gpu_inventory() if g["free_mb"] >= 2000]
        gpus = [str(g["index"]) for g in sorted(
            inv, key=lambda g: -g["free_mb"])]
    else:
        gpus = [g.strip() for g in gpus_cfg.split(",") if g.strip()]
    plan = (f"freefuzz plan: workers={workers} (auto={auto} cap={cap} "
            f"ram/worker={per_ram}MB) gpus={gpus or '-'}; {gpu_summary()}")
    return gpus or [""], workers, plan


def cov_workers_plan(ov):
    """覆盖率回放：每 worker 导入一次框架（RSS 2~9GB）。"""
    explicit = int(config.get("cov_workers", ov) or 0)
    cap = int(config.get("cov_worker_cap", ov))
    per_ram = int(config.get("cov_ram_per_worker_mb", ov))
    auto = min(cap, max(2, cpu_count() // 4),
               max(1, mem_budget_mb() // max(1, per_ram)))
    workers = explicit if explicit > 0 else auto
    return workers, (f"coverage plan: workers={workers} (auto={auto} "
                     f"cap={cap} ram/worker={per_ram}MB)")


def dfuzz_plan(ov):
    """DFuzz genPrograms 分片（每片一个进程，LLM 调用为主）。"""
    explicit = int(config.get("dfuzz_shards", ov) or 0)
    cap = int(config.get("dfuzz_shard_cap", ov))
    per_ram = int(config.get("dfuzz_ram_per_shard_mb", ov))
    auto = min(cap, max(2, cpu_count() // 6),
               max(1, mem_budget_mb() // max(1, per_ram)))
    shards = explicit if explicit > 0 else auto
    return shards, (f"dfuzz plan: shards={shards} (auto={auto} cap={cap} "
                    f"ram/shard={per_ram}MB) llm_threads="
                    f"{config.get('dfuzz_llm_threads', ov)}")


def mirrorfuzz_plan(ov):
    """MirrorFuzz：按 API 分片，每片独立 run 树/Results（进程数=分片）。"""
    explicit = int(config.get("mirrorfuzz_shards", ov) or 0)
    cap = int(config.get("mirrorfuzz_shard_cap", ov))
    per_ram = int(config.get("mirrorfuzz_ram_per_shard_mb", ov))
    auto = min(cap, max(2, cpu_count() // 4),
               max(1, mem_budget_mb() // max(1, per_ram)))
    shards = explicit if explicit > 0 else auto
    return shards, (f"mirrorfuzz plan: shards={shards} (auto={auto} cap={cap} "
                    f"ram/shard={per_ram}MB)")


def sf_plan(ov):
    """SF 保持低并发：变异执行 4，LLM 阶段 8。"""
    mut = int(config.get("sf_mut_workers", ov) or 4)
    llm = int(config.get("sf_llm_workers", ov) or 8)
    return mut, llm, f"sf plan: mut_workers={mut} llm_workers={llm} (固定低并发)"
