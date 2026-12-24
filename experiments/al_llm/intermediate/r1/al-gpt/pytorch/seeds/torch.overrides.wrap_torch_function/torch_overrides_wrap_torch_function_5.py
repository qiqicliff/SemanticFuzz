import torch
events = []
class TensorProxy:
    def __init__(self, tensor):
        self.tensor = tensor
    def __torch_function__(self, func, types, args=(), kwargs=None):
        events.append((func, types, kwargs))
        return args[0].tensor + 5
def first_argument(*args, **kwargs):
    return args[0]
wrapped = torch.overrides.wrap_torch_function(first_argument, "add")
source = torch.tensor([2.0, 4.0])
proxy = TensorProxy(source)
result = wrapped(proxy, scale=2)
assert len(events) == 1
assert TensorProxy in events[0][1]
assert events[0][2] == {"scale": 2}
assert torch.equal(result, source + 5)
