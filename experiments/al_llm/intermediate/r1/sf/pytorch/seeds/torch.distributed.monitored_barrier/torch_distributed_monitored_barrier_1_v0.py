import torch
import torch.distributed as dist
import torch.multiprocessing as mp
import time

def _test_monitored_barrier(rank, world_size):
    torch.cuda.set_device(rank)
    dist.init_process_group(backend="gloo", rank=rank, world_size=world_size)
    if rank == 0:
        time.sleep(2)
    try:
        dist.monitored_barrier(timeout=time.timedelta(seconds=1))
    except RuntimeError as e:
        if "timed out" in str(e):
            return
    raise RuntimeError("Expected timeout error but none occurred")

def test_torch_distributed_monitored_barrier():
    world_size = 2
    mp.spawn(_test_monitored_barrier, args=(world_size,), nprocs=world_size, join=True)