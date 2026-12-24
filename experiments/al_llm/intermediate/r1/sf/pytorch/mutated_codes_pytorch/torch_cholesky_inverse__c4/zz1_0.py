import torch
L = torch.tensor([9223372036854775807, 9223372036854775807], dtype=torch.
    float32)
result = torch.cholesky_inverse(L)
assert result.shape == L.shape
assert result.dtype == L.dtype
assert not torch.isnan(result).any()
assert not torch.isinf(result).any()
L_upper = torch.tensor([[2.0, 1.0], [0.0, 2.0]], dtype=torch.float32)
result_upper = torch.cholesky_inverse(L_upper, upper=True)
assert result_upper.shape == L_upper.shape
assert result_upper.dtype == L_upper.dtype
assert not torch.isnan(result_upper).any()
assert not torch.isinf(result_upper).any()
