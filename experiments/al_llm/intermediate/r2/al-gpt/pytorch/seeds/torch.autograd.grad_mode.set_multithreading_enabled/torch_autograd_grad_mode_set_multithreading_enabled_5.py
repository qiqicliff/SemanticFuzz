import torch
import threading

results = []

def calculate(mode, size):
    with torch.autograd.grad_mode.set_multithreading_enabled(mode):
        value = torch.randn(size, size, requires_grad=True)
        output = (value @ value.t()).sum()
        output.backward()
        results.append((mode, tuple(value.grad.shape)))

threads = []
for mode in (True, False, True, False):
    thread = threading.Thread(target=calculate, args=(mode, 5))
    threads.append(thread)
    thread.start()

for thread in threads:
    thread.join()

print(len(results))
print(sorted(results, key=lambda item: int(item[0])))
