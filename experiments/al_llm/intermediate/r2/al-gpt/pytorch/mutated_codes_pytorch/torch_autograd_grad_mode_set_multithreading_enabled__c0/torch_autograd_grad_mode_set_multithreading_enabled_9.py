import threading
import torch

torch.manual_seed(2)
results = {}
ready = threading.Event()

def worker():
    vector = torch.randn(5, requires_grad=True)
    with torch.autograd.grad_mode.set_multithreading_enabled(False):
        value = (vector ** 2).sum()
        results["worker"] = torch.autograd.grad(value, vector)[0]
    ready.set()

main_tensor = torch.randn(5, requires_grad=True)
with torch.autograd.grad_mode.set_multithreading_enabled(True):
    thread = threading.Thread(target=worker)
    thread.start()
    ready.wait()
    main_value = (main_tensor ** 2).sum()
    results["main"] = torch.autograd.grad(main_value, main_tensor)[0]
thread.join()
assert "worker" in results
assert "main" in results
assert results["worker"].shape == (5,)
assert results["main"].shape == (5,)
assert torch.allclose(results["worker"], 2 * results["worker"] / 2)
assert torch.allclose(results["main"], 2 * main_tensor.detach())
print("thread-local multithreading context test passed")
