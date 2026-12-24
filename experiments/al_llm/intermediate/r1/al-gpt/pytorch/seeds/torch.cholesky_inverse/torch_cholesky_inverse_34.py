import torch
L_batch = torch.tensor([[[2.0, 0.0], [0.5, 1.5]], [[1.0, 0.0], [-0.25, 2.0]]], dtype=torch.float64)
result = torch.cholesky_inverse(L_batch, upper=False)
A_batch = L_batch @ L_batch.transpose(-1, -2)
expected = torch.linalg.inv(A_batch)
identity = torch.eye(2, dtype=torch.float64).expand(2, 2, 2)
assert result.shape == (2, 2, 2)
assert result.dtype == torch.float64
assert torch.allclose(result, expected, atol=1e-12, rtol=1e-12)
assert torch.allclose(result, result.transpose(-1, -2), atol=1e-12, rtol=1e-12)
assert torch.allclose(A_batch @ result, identity, atol=1e-12, rtol=1e-12)
assert torch.isfinite(result).all()
assert (torch.diagonal(result, dim1=-2, dim2=-1) > 0).all()
assert torch.allclose(result[0], torch.linalg.inv(A_batch[0]), atol=1e-12, rtol=1e-12)
assert torch.allclose(result[1], torch.linalg.inv(A_batch[1]), atol=1e-12, rtol=1e-12)
assert not result.requires_grad
assert result.contiguous()
