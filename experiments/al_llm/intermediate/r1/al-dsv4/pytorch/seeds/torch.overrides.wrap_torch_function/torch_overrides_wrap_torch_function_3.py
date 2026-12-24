import torch

def dummy_func(*args, **kwargs):
    return args[0] - args[1]

wrapped_func = torch.overrides.wrap_torch_function(dummy_func, "sub")
a = torch.tensor([5.0])
b = torch.tensor([2.0])
result = wrapped_func(a, b)
assert callable(wrapped_func)
assert wrapped_func.__name__ == "sub"
assert isinstance(result, torch.Tensor)
assert torch.equal(result, torch.tensor([3.0]))
assert result.item() == 3.0
assert result.shape == (1,)
