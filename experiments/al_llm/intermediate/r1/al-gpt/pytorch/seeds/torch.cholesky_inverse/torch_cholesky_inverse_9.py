import torch

torch.manual_seed(0)
A = torch.tensor(
    [[[4.0, 2.0], [2.0, 5.0]], [[9.0, -3.0], [-3.0, 5.0]]],
    dtype=torch.float32,
)
L = torch.linalg.cholesky(A)
result = torch.cholesky_inverse(L)
expected = torch.linalg.inv(A)
identity = torch.eye(2).expand(2, 2, 2)

assert result.shape == (2, 2, 2)
assert result.ndim == 3
assert result.dtype == A.dtype
assert torch.allclose(result, expected, atol=1e-6)
assert torch.allclose(result @ A, identity, atol=1e-6)
assert torch.allclose(A @ result, identity, atol=1e-6)
assert torch.allclose(result, result.transpose(-1, -2), atol=1e-7)
assert torch.isfinite(result).all()
print(result)
