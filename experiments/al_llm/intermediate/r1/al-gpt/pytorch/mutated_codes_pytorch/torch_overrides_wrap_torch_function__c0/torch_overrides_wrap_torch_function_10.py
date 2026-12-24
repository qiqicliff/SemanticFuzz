import torch
def dummy_func(value, scale=1.0, bias=0.0):
    return value * scale + bias
wrapped_func = torch.overrides.wrap_torch_function(dummy_func, "scaled_add")
values = torch.tensor([1.0, 2.0, 3.0])
result = wrapped_func(values, scale=3.0, bias=-1.0)
assert callable(wrapped_func)
assert wrapped_func.__name__ == "dummy_func"
assert isinstance(result, torch.Tensor)
assert result.shape == torch.Size([3])
assert result.dtype == torch.float32
assert result.device == values.device
assert not result.requires_grad
assert result.tolist() == [2.0, 5.0, 8.0]
torch.testing.assert_close(result, torch.tensor([2.0, 5.0, 8.0]))
