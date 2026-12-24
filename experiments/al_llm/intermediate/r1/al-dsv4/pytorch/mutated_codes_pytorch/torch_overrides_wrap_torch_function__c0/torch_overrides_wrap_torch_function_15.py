import torch

def custom_mul(*args, **kwargs):
    return args[0] * args[1]

wrapped_mul = torch.overrides.wrap_torch_function(custom_mul, "mul")
a = torch.tensor([[1.0], [2.0]])
b = torch.tensor([3.0, 4.0])
result = wrapped_mul(a, b)
assert callable(wrapped_mul)
assert isinstance(result, torch.Tensor)
assert result.shape == (2, 2)
assert torch.equal(result, torch.tensor([[3.0, 4.0], [6.0, 8.0]]))
assert result.dtype == torch.float32
print(result)
