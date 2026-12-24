import datetime, os, tempfile, time
import torch.distributed as dist
import torch.multiprocessing as mp
def worker(rank, path):
    dist.init_process_group("gloo", init_method=f"file://{path}", rank=rank, world_size=2)
    if rank == 0:
        try:
            dist.monitored_barrier(timeout=datetime.timedelta(seconds=1), wait_all_ranks=True)
        except RuntimeError as exc:
            assert "1" in str(exc)
    else:
        time.sleep(3)
    dist.destroy_process_group()
if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as tmp:
        mp.spawn(worker, args=(os.path.join(tmp, "store"),), nprocs=2, join=True)
