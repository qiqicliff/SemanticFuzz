import torch
def dummy_func(*args, **kwargs):
    return args[0]
wrapped_func = torch.overrides.wrap_torch_function(dummy_func, "add")
left = torch.tensor([1.0, 2.0])
right = torch.tensor([3.0, 4.0])
result = wrapped_func(left, right)
assert callable(wrapped_func)
assert isinstance(result, torch.Tensor)
assert result is left
assert torch.equal(result, left)
assert result.shape == torch.Size([2])
assert result.dtype == torch.float32
assert result.tolist() == [1.0, 2.0]
assert wrapped_func.__name__ == "dummy_func"
