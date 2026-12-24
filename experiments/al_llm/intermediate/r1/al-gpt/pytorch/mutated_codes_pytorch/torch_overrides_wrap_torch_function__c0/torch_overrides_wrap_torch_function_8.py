import torch
def dummy_func(*args, **kwargs):
    return args[0] + args[1]
wrapped_func = torch.overrides.wrap_torch_function(dummy_func, "add")
left = torch.tensor([1.0, 2.0])
right = torch.tensor([2.0, 4.0])
result = wrapped_func(left, right)
assert callable(wrapped_func)
assert wrapped_func.__name__ == "dummy_func"
assert isinstance(result, torch.Tensor)
assert result.shape == torch.Size([2])
assert result.dtype == torch.float32
assert result.device == left.device
assert not result.requires_grad
torch.testing.assert_close(result, torch.tensor([3.0, 6.0]))
