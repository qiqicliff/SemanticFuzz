import torch

L = torch.tensor([[2.0, 0.0], [1.0, 2.0]], dtype=torch.float32)
expected = torch.linalg.inv(L @ L.mT)
result = torch.cholesky_inverse(L)
assert result.shape == (2, 2)
assert result.dtype == torch.float32
assert torch.allclose(result, expected, atol=1e-6, rtol=1e-6)
assert torch.allclose(result, result.mT, atol=1e-6, rtol=1e-6)
assert torch.allclose(result @ (L @ L.mT), torch.eye(2), atol=1e-6, rtol=1e-6)
assert torch.isfinite(result).all()

L3 = torch.tensor([[2.0, 0.0, 0.0], [1.0, 3.0, 0.0], [-1.0, 2.0, 4.0]], dtype=torch.float32)
expected3 = torch.linalg.inv(L3 @ L3.mT)
result3 = torch.cholesky_inverse(L3)
assert result3.shape == (3, 3)
assert torch.allclose(result3, expected3, atol=1e-6, rtol=1e-6)
assert torch.allclose(result3, result3.mT, atol=1e-6, rtol=1e-6)
assert torch.allclose(result3 @ (L3 @ L3.mT), torch.eye(3), atol=1e-6, rtol=1e-6)
assert torch.isfinite(result3).all()
assert torch.linalg.det(result3) > 0
