import torch
import threading

states = []

def record_state(label, mode):
    with torch.autograd.grad_mode.set_multithreading_enabled(mode):
        states.append((label, mode))
        q = torch.randn(4, 4, requires_grad=True)
        loss = q.pow(3).mean()
        loss.backward()
        states.append((label + "_grad", q.grad is not None))

record_state("main_false", False)
record_state("main_true", True)

def child():
    record_state("child_false", False)
    record_state("child_true", True)

thread = threading.Thread(target=child)
thread.start()
thread.join()
for item in states:
    print(item)
