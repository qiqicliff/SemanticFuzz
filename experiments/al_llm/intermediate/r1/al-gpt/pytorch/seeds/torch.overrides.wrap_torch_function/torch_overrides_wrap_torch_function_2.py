import torch
calls = []
def dummy_func(*args, **kwargs):
    return args[0]
wrapped_func = torch.overrides.wrap_torch_function(dummy_func, "add")
class Probe:
    def __torch_function__(self, func, types, args=(), kwargs=None):
        calls.append((func, len(args)))
        return torch.tensor([9.0])
probe = Probe()
result = wrapped_func(probe, torch.tensor([2.0]))
assert isinstance(result, torch.Tensor)
assert torch.equal(result, torch.tensor([9.0]))
assert len(calls) == 1
assert callable(calls[0][0])
