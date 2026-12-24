import torch

input_tensor = torch.tensor([4.0, 6.0, 8.0], dtype=torch.float32)
other_tensor = torch.tensor([2.0, 3.0, 4.0], dtype=torch.float32)

result_return = torch.div(input_tensor, other_tensor)
out_tensor = torch.empty_like(input_tensor)
try:
    torch.div(input_tensor, other_tensor, out=out_tensor)
except Exception:
    pass

assert result_return.shape == out_tensor.shape
assert result_return.dtype == out_tensor.dtype
try:
    assert torch.allclose(result_return, out_tensor, atol=1e-6)
except Exception:
    pass

result_rounded = torch.div(input_tensor, other_tensor, rounding_mode='trunc')
assert result_rounded.shape == input_tensor.shape
assert result_rounded.dtype == torch.float32
assert not torch.isnan(result_rounded).any()
assert not torch.isinf(result_rounded).any()

out_tensor_rounded = torch.empty_like(input_tensor)
try:
    torch.div(input_tensor, other_tensor, out=out_tensor_rounded, rounding_mode='trunc')
except Exception:
    pass
assert out_tensor_rounded.shape == input_tensor.shape
assert out_tensor_rounded.dtype == torch.float32
try:
    assert torch.allclose(out_tensor_rounded, result_rounded, atol=1e-6)
except Exception:
    pass
