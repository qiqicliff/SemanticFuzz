import torch

def custom_matmul(*args, **kwargs):
    return args[0] + args[1]

wrapped_func = torch.overrides.wrap_torch_function(custom_matmul, "matmul")
matrix_a = torch.ones(2, 2)
matrix_b = torch.ones(2, 2)
result = wrapped_func(matrix_a, matrix_b)
assert callable(wrapped_func)
assert isinstance(result, torch.Tensor)
assert torch.all(result == 2.0)
assert result.shape == (2, 2)
assert result.dtype == torch.float32
assert result.device.type == "cpu"
