import torch
import torch.distributed as dist
import torch.multiprocessing as mp
import datetime

def worker(rank, world_size):
    dist.init_process_group(backend="gloo", rank=rank, world_size=world_size)
    group = dist.new_group(ranks=list(range(world_size)))
    dist.monitored_barrier(group=group, timeout=datetime.timedelta(seconds=10), wait_all_ranks=False)
    dist.destroy_process_group()

def main():
    world_size = 2
    mp.spawn(worker, args=(world_size,), nprocs=world_size, join=True)

if __name__ == "__main__":
    main()
