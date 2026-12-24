import torch
for dtype in (torch.complex64, torch.complex128):
    base = torch.tensor([[1.0 + 0.5j, 0.2 - 0.3j], [0.4 + 0.1j, 1.2 - 0.2j]], dtype=dtype)
    matrix = base @ base.mH + 2 * torch.eye(2, dtype=dtype)
    factor = torch.linalg.cholesky(matrix)
    actual = torch.cholesky_inverse(factor)
    expected = torch.linalg.inv(matrix)
    tolerance = 1e-5 if dtype == torch.complex64 else 1e-12
    assert actual.dtype == dtype
    assert torch.allclose(actual, expected, atol=tolerance, rtol=tolerance)
    assert torch.allclose(actual, actual.mH, atol=tolerance, rtol=tolerance)
    assert torch.allclose(matrix @ actual, torch.eye(2, dtype=dtype), atol=tolerance, rtol=tolerance)
    upper = factor.mH.contiguous()
    upper_actual = torch.cholesky_inverse(upper, upper=True)
    assert torch.allclose(upper_actual, expected, atol=tolerance, rtol=tolerance)
    output = torch.empty_like(matrix)
    torch.cholesky_inverse(factor, out=output)
    assert torch.allclose(output, expected, atol=tolerance, rtol=tolerance)
    assert torch.isfinite(output).all()
    assert torch.linalg.eigvalsh(actual).real.min() > 0
print("complex dtype checks passed")
