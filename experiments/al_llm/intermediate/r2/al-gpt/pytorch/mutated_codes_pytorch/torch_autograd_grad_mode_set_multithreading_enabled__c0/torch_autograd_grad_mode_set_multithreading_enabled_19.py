import torch
import threading
from torch.autograd.grad_mode import set_multithreading_enabled

results = {}
lock = threading.Lock()

def worker(mode):
    torch.manual_seed(11 if mode else 17)
    x = torch.randn(4, 4, requires_grad=True)
    with set_multithreading_enabled(mode):
        loss = (x.sin() * x.square()).sum()
        gradient = torch.autograd.grad(loss, x)[0]
    with lock:
        results[mode] = (loss.item(), gradient)

threads = []
for mode in (True, False):
    thread = threading.Thread(target=worker, args=(mode,))
    threads.append(thread)
    thread.start()
for thread in threads:
    thread.join()
assert set(results) == {True, False}
assert all(torch.isfinite(value[1]).all() for value in results.values())
print(results[True][0])
print(results[False][0])
print(results[True][1].shape)
print(results[False][1].shape)
print("thread-local execution passed")
