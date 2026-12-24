import torch
def scale_value(tensor, factor=1.0):
    return tensor * factor
wrapped = torch.overrides.wrap_torch_function(scale_value, "scale_value")
values = torch.arange(4, dtype=torch.float32)
result = wrapped(values, factor=2.5)
assert callable(wrapped)
assert isinstance(result, torch.Tensor)
assert result.shape == values.shape
assert torch.equal(result, torch.tensor([0.0, 2.5, 5.0, 7.5]))
assert result.dtype == values.dtype
assert result[0].item() == 0.0
assert result[-1].item() == 7.5
assert result.device == values.device
assert result.requires_grad is False
