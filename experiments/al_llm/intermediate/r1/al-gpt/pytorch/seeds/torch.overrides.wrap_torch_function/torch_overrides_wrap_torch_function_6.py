import torch
calls = []
class Alternate:
    def __torch_function__(self, func, types, args=(), kwargs=None):
        calls.append((func, types, args, kwargs))
        return torch.tensor([42.0])
def choose(*args, **kwargs):
    return args[0]
wrapped = torch.overrides.wrap_torch_function(choose, "add")
plain = torch.tensor([7.0])
result = wrapped(plain, Alternate(), mode="override")
assert len(calls) == 1
assert Alternate in calls[0][1]
assert calls[0][3] == {"mode": "override"}
assert torch.equal(result, torch.tensor([42.0]))
assert isinstance(result, torch.Tensor)
assert result.item() == 42.0
