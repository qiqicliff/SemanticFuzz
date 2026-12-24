import torch
L_float = torch.tensor([9223372036854775807, 9223372036854775807], dtype=
    torch.float32)
result_float = torch.cholesky_inverse(L_float)
assert result_float.shape == L_float.shape and result_float.dtype == torch.float32
L_double = torch.tensor([[2.0, 0.0], [1.0, 2.0]], dtype=torch.float64)
result_double = torch.cholesky_inverse(L_double)
assert result_double.shape == L_double.shape and result_double.dtype == torch.float64
L_cfloat = torch.tensor([[2.0 + 1.0j, 0.0], [1.0 + 0.5j, 2.0 + 1.0j]],
    dtype=torch.complex64)
result_cfloat = torch.cholesky_inverse(L_cfloat)
assert result_cfloat.shape == L_cfloat.shape and result_cfloat.dtype == torch.complex64
L_cdouble = torch.tensor([[2.0 + 1.0j, 0.0], [1.0 + 0.5j, 2.0 + 1.0j]],
    dtype=torch.complex128)
result_cdouble = torch.cholesky_inverse(L_cdouble)
assert result_cdouble.shape == L_cdouble.shape and result_cdouble.dtype == torch.complex128
L_upper = torch.tensor([[2.0, 1.0], [0.0, 2.0]], dtype=torch.float32)
result_upper = torch.cholesky_inverse(L_upper, upper=True)
assert result_upper.shape == L_upper.shape
out_tensor = torch.empty_like(L_float)
torch.cholesky_inverse(L_float, out=out_tensor)
assert out_tensor.shape == L_float.shape and out_tensor.dtype == torch.float32
