import torch

def dummy_func(*args, **kwargs):
    return kwargs.get("other", args[0])

wrapped_func = torch.overrides.wrap_torch_function(dummy_func, "add")

a = torch.tensor([5.0])
b = torch.tensor([6.0])
result = wrapped_func(a, b, other=a)

assert callable(wrapped_func)

assert isinstance(result, torch.Tensor)
assert torch.equal(result, a)
