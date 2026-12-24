import torch
def first_argument(*args, **kwargs):
    return args[0]
wrapped = torch.overrides.wrap_torch_function(first_argument, "add")
left = torch.tensor([1.0, 2.0])
right = torch.tensor([3.0, 4.0])
result = wrapped(left, right)
assert callable(wrapped)
assert isinstance(result, torch.Tensor)
assert result is left
assert torch.equal(result, left)
assert result.shape == torch.Size([2])
assert result.dtype == torch.float32
assert torch.equal(wrapped(left), left)
print("program 1 passed")
