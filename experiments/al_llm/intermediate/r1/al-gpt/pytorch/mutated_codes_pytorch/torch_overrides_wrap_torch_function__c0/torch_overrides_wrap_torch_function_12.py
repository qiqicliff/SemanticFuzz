import torch
def dummy_func(*args, **kwargs):
    return args[0] + kwargs.get("offset", 0)
wrapped_func = torch.overrides.wrap_torch_function(dummy_func, "add")
x = torch.tensor([1.0, 2.0])
result = wrapped_func(x, torch.tensor([9.0]), offset=3)
assert callable(wrapped_func)
assert isinstance(result, torch.Tensor)
assert torch.equal(result, torch.tensor([4.0, 5.0]))
assert result.shape == (2,)
assert result.dtype == torch.float32
assert wrapped_func.__name__ == "dummy_func"
second = wrapped_func(torch.tensor([7.0]))
assert torch.equal(second, torch.tensor([7.0]))
print(result.tolist())
