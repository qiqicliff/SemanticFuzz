import torch
def add_values(*args, **kwargs):
    return args[0] + args[1]
wrapped = torch.overrides.wrap_torch_function(add_values, "add_values")
left = torch.tensor([1.0, 2.0])
right = torch.tensor([3.0, 4.0])
result = wrapped(left, right)
assert callable(wrapped)
assert isinstance(result, torch.Tensor)
assert result.shape == torch.Size([2])
assert torch.equal(result, torch.tensor([4.0, 6.0]))
assert result.dtype == torch.float32
assert result.device == left.device
assert result.numel() == 2
assert not result.requires_grad
