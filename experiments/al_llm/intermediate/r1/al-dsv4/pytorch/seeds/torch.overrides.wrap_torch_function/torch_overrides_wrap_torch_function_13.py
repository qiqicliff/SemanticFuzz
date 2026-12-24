import torch

def custom_add(*args, **kwargs):
    return args[0] + args[1] * kwargs.get("alpha", 1)

wrapped_add = torch.overrides.wrap_torch_function(custom_add, "add")
x = torch.tensor([2.0])
y = torch.tensor([3.0])
result = wrapped_add(x, y, alpha=2)
assert callable(wrapped_add)
assert torch.equal(result, torch.tensor([8.0]))
assert result.shape == (1,)
assert result.dtype == torch.float32
assert result.item() == 8.0
print(result)
