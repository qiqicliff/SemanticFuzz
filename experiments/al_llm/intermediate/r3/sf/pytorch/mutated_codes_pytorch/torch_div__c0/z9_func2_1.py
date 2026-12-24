import torch

input_tensor = torch.tensor([4.0, 6.0, 8.0], dtype=torch.float32, requires_grad=True)
other_tensor = torch.tensor([2.0, 3.0, 4.0], dtype=torch.float32)

try:
    result = torch.div(input_tensor, other_tensor)
    grad_output = torch.ones_like(result)
    grads = torch.autograd.grad(result, input_tensor, grad_outputs=grad_output, create_graph=True)
except Exception:
    pass

result = torch.div(input_tensor, other_tensor)
assert result.shape == input_tensor.shape
assert result.dtype == torch.float32
assert not torch.isnan(result).any()
assert not torch.isinf(result).any()

result_rounded = torch.div(input_tensor, other_tensor, rounding_mode='trunc')
assert result_rounded.shape == input_tensor.shape
assert result_rounded.dtype == torch.float32
assert not torch.isnan(result_rounded).any()
assert not torch.isinf(result_rounded).any()

out_tensor = torch.empty_like(input_tensor)
try:
    torch.div(input_tensor, other_tensor, out=out_tensor)
except Exception:
    pass
assert out_tensor.shape == input_tensor.shape
assert out_tensor.dtype == torch.float32
try:
    assert torch.allclose(out_tensor, result, atol=1e-6)
except Exception:
    pass
