import torch
A = torch.tensor([[[4.0, 1.0], [1.0, 3.0]], [[5.0, -1.0], [-1.0, 2.0]]])
L = torch.linalg.cholesky(A)
result = torch.cholesky_inverse(L, upper=False)
expected = torch.linalg.inv(A)
assert result.shape == (2, 2, 2)
assert result.dtype == A.dtype
assert torch.allclose(result, expected, atol=1e-6, rtol=1e-6)
assert torch.allclose(result, result.transpose(-1, -2), atol=1e-6)
assert torch.allclose(L @ L.transpose(-1, -2), A, atol=1e-6)
identity = A @ result
expected_identity = torch.eye(2).expand(2, 2, 2)
assert torch.allclose(identity, expected_identity, atol=1e-6)
assert torch.all(torch.diagonal(L, dim1=-2, dim2=-1) > 0)
assert torch.count_nonzero(torch.triu(L, diagonal=1)) == 0
out = torch.empty_like(A)
returned = torch.cholesky_inverse(L, out=out)
assert returned.data_ptr() == out.data_ptr()
assert torch.allclose(out, expected, atol=1e-6)
print("batched inverse test passed")
