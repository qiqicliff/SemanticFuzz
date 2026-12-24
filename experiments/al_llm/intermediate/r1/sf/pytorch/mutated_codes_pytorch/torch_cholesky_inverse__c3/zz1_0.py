import torch
L_real = torch.tensor([9223372036854775807, 9223372036854775807], dtype=
    torch.float32)
result_real = torch.cholesky_inverse(L_real)
assert result_real.shape == L_real.shape
assert result_real.dtype == L_real.dtype
L_complex = torch.tensor([[2.0 + 1.0j, 0.0], [1.0 + 1.0j, 2.0 + 0.5j]],
    dtype=torch.complex64)
result_complex = torch.cholesky_inverse(L_complex)
assert result_complex.shape == L_complex.shape
assert result_complex.dtype == L_complex.dtype
L_upper = torch.tensor([[2.0, 1.0], [0.0, 2.0]], dtype=torch.float32)
result_upper = torch.cholesky_inverse(L_upper, upper=True)
assert result_upper.shape == L_upper.shape
result_lower = torch.cholesky_inverse(L_complex, upper=False)
assert result_lower.shape == L_complex.shape
out_tensor = torch.empty_like(L_real)
torch.cholesky_inverse(L_real, out=out_tensor)
assert out_tensor.shape == L_real.shape
assert torch.equal(out_tensor, torch.cholesky_inverse(L_real))
