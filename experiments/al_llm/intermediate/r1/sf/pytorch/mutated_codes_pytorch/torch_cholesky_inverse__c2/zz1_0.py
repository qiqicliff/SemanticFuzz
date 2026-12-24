import torch
L = torch.tensor([9223372036854775807, 9223372036854775807], dtype=torch.
    float32)
result = torch.cholesky_inverse(L)
assert result.shape == L.shape
assert result.dtype == L.dtype
result_upper = torch.cholesky_inverse(L, upper=True)
assert result_upper.shape == L.shape
assert result_upper.dtype == L.dtype
