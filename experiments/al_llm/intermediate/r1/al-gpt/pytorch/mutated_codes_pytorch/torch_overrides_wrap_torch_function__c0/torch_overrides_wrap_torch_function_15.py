import torch
events = []
def combine(*args, **kwargs):
    return args[0] + args[1]
wrapped = torch.overrides.wrap_torch_function(combine, "combine")
class Proxy:
    def __torch_function__(self, func, types, args=(), kwargs=None):
        events.append((func.__name__, len(args)))
        return torch.tensor([99.0])
result = wrapped(Proxy(), torch.tensor([1.0]))
assert isinstance(result, torch.Tensor)
assert torch.equal(result, torch.tensor([99.0]))
assert len(events) == 1
fallback = wrapped(torch.tensor([2.0]), torch.tensor([3.0]))
assert torch.equal(fallback, torch.tensor([5.0]))
print(fallback.tolist())
