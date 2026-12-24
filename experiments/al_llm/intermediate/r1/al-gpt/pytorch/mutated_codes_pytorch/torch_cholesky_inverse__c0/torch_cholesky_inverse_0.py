import torch
A = torch.tensor([[4.0, 1.0], [1.0, 3.0]], dtype=torch.float64)
L = torch.linalg.cholesky(A)
result = torch.cholesky_inverse(L)
expected = torch.linalg.inv(A)
assert result.shape == (2, 2)
assert result.dtype == torch.float64
assert torch.allclose(result, expected, atol=1e-10, rtol=1e-10)
assert torch.allclose(result, result.T, atol=1e-12)
identity = A @ result
assert torch.allclose(identity, torch.eye(2, dtype=A.dtype), atol=1e-10)
assert torch.allclose(L @ L.T, A)
assert torch.all(torch.diagonal(L) > 0)
assert torch.count_nonzero(torch.triu(L, diagonal=1)) == 0
result_again = torch.cholesky_inverse(L, upper=False)
assert torch.equal(result, result_again)
out = torch.empty_like(A)
returned = torch.cholesky_inverse(L, out=out)
assert returned.data_ptr() == out.data_ptr()
assert torch.allclose(out, expected)
print("lower-triangular inverse test passed")
