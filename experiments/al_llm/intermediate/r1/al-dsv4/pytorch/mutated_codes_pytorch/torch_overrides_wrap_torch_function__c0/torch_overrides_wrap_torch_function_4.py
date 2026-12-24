import torch

def dummy_func(*args, **kwargs):
    return args[0]

wrapped_func = torch.overrides.wrap_torch_function(dummy_func, "add")

a = torch.tensor([1.0, 2.0])

b = torch.tensor([3.0, 4.0])
result = wrapped_func(a, b)

assert callable(wrapped_func)
assert isinstance(result, torch.Tensor)
assert torch.equal(result, a)
