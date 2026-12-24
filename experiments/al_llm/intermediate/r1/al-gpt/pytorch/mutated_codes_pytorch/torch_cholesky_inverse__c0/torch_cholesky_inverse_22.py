import torch
factors = torch.tensor([[[2.0, 0.0], [1.0, 2.0]], [[3.0, 0.0], [-1.0, 1.5]]], dtype=torch.float64)
result = torch.cholesky_inverse(factors)
matrices = factors @ factors.transpose(-2, -1)
expected = torch.linalg.inv(matrices)
assert result.shape == (2, 2, 2)
torch.testing.assert_close(result, expected)
for index in range(factors.shape[0]):
    factor = factors[index]
    actual = torch.cholesky_inverse(factor)
    reference = torch.linalg.inv(factor @ factor.T)
    torch.testing.assert_close(actual, reference)
identity = torch.eye(2, dtype=torch.float64)
assert torch.allclose(matrices @ result, identity.expand_as(result))
assert torch.allclose(result, result.transpose(-2, -1))
assert torch.isfinite(result).all()
assert torch.all(torch.diagonal(result, dim1=-2, dim2=-1) > 0)
print(result)
