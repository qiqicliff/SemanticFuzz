import torch

def custom_matmul(*args, **kwargs):
    return args[0].matmul(args[1])

wrapped_matmul = torch.overrides.wrap_torch_function(custom_matmul, "matmul")
a = torch.ones(2, 3)
b = torch.ones(3, 2)
result = wrapped_matmul(a, b)
assert callable(wrapped_matmul)
assert isinstance(result, torch.Tensor)
assert result.shape == (2, 2)
assert torch.all(result == 3)
assert result.dtype == torch.float32
print(result)
