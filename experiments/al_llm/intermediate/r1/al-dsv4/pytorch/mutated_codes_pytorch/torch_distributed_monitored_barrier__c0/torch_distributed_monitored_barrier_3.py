import torch
import torch.distributed as dist
import torch.multiprocessing as mp
import datetime

def worker(rank, world_size):
    dist.init_process_group(backend="gloo", rank=rank, world_size=world_size)
    timeout = datetime.timedelta(seconds=15)
    dist.monitored_barrier(timeout=timeout, wait_all_ranks=True)
    dist.destroy_process_group()

def main():
    world_size = 2
    mp.spawn(worker, args=(world_size,), nprocs=world_size, join=True)

if __name__ == "__main__":
    main()
