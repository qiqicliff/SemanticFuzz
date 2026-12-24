import torch

def custom_add(*args, **kwargs):
    return args[0] + args[1]

wrapped_add = torch.overrides.wrap_torch_function(custom_add, "add")
a = torch.tensor([1.0])
b = torch.tensor([2.0])
result = wrapped_add(a, b)
assert callable(wrapped_add)
assert isinstance(result, torch.Tensor)
assert torch.equal(result, torch.tensor([3.0]))
assert result.shape == (1,)
assert result.dtype == torch.float32
print(result)
