import torch
x = torch.tensor([9223372036854775807, 9223372036854775807, 
    9223372036854775807])
y = torch.tensor([2.0, 3.0, 4.0])
result = torch.logaddexp(x, y)
assert result.shape == x.shape
assert result.dtype == x.dtype
assert not torch.isnan(result).any()
assert not torch.isinf(result).any()
out_tensor = torch.empty_like(x)
torch.logaddexp(x, y, out=out_tensor)
assert torch.equal(result, out_tensor)
x_float16 = torch.tensor([1.0, 2.0, 3.0], dtype=torch.float16)
y_float16 = torch.tensor([2.0, 3.0, 4.0], dtype=torch.float16)
result_float16 = torch.logaddexp(x_float16, y_float16)
assert result_float16.dtype == torch.float16
x_scalar = torch.tensor(1.0)
y_scalar = torch.tensor(2.0)
result_scalar = torch.logaddexp(x_scalar, y_scalar)
assert result_scalar.shape == torch.Size([])
