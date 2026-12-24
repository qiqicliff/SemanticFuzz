import torch
def add_bias(tensor, bias=0.0):
    return tensor + bias
wrapped = torch.overrides.wrap_torch_function(add_bias, "add_bias")
matrix = torch.eye(3, dtype=torch.float64)
result = wrapped(matrix, bias=0.25)
expected = matrix + 0.25
assert callable(wrapped)
assert isinstance(result, torch.Tensor)
assert result.shape == torch.Size([3, 3])
assert torch.allclose(result, expected)
assert torch.allclose(result.diag(), torch.full((3,), 1.25, dtype=torch.float64))
assert torch.allclose(result[0, 1:], torch.full((2,), 0.25, dtype=torch.float64))
assert result.dtype == torch.float64
assert not result.requires_grad
