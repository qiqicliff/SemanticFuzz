import torch.distributed as dist
import torch.multiprocessing as mp
from datetime import timedelta

def worker(rank, world_size):
    dist.init_process_group("gloo", init_method="tcp://127.0.0.1:29611", rank=rank, world_size=world_size)
    dist.monitored_barrier(timeout=timedelta(seconds=10), wait_all_ranks=True)
    dist.destroy_process_group()

def test_monitored_barrier():
    world_size = 2
    mp.spawn(worker, args=(world_size,), nprocs=world_size, join=True)

if __name__ == "__main__":
    test_monitored_barrier()
