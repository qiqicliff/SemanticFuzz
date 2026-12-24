import torch

U = torch.tensor([[2.0, 1.0], [0.0, 3.0]], dtype=torch.float64)
expected = torch.linalg.inv(U.mT @ U)
out = torch.empty_like(U)
result = torch.cholesky_inverse(U, upper=True, out=out)
assert result is out
assert result.shape == (2, 2)
assert torch.allclose(result, expected, atol=1e-12, rtol=1e-12)
assert torch.allclose(result, result.mT, atol=1e-12, rtol=1e-12)
assert torch.allclose(result @ (U.mT @ U), torch.eye(2, dtype=U.dtype), atol=1e-12, rtol=1e-12)
assert torch.isfinite(result).all()

U3 = torch.tensor([[2.0, -1.0, 0.5], [0.0, 3.0, 1.0], [0.0, 0.0, 4.0]], dtype=torch.float64)
expected3 = torch.linalg.inv(U3.mT @ U3)
out3 = torch.empty_like(U3)
result3 = torch.cholesky_inverse(U3, upper=True, out=out3)
assert result3 is out3
assert torch.allclose(result3, expected3, atol=1e-12, rtol=1e-12)
assert torch.allclose(result3, result3.mT, atol=1e-12, rtol=1e-12)
assert torch.allclose(result3 @ (U3.mT @ U3), torch.eye(3, dtype=U3.dtype), atol=1e-12, rtol=1e-12)
assert torch.isfinite(result3).all()
