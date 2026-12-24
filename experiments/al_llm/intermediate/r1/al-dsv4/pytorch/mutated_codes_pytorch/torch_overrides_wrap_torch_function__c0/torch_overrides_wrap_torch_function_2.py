import torch

def dummy_func(*args, **kwargs):
    return args[0] * args[1] * kwargs.get("scale", 1)

wrapped_func = torch.overrides.wrap_torch_function(dummy_func, "mul")
a = torch.tensor([3.0])
b = torch.tensor([4.0])
result = wrapped_func(a, b, scale=2)
assert callable(wrapped_func)
assert wrapped_func.__name__ == "mul"
assert isinstance(result, torch.Tensor)
assert torch.equal(result, torch.tensor([24.0]))
assert result.item() == 24.0
assert result.shape == (1,)
