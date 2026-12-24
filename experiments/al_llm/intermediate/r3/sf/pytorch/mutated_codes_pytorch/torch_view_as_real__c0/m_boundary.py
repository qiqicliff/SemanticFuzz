import torch

input_tensor = torch.complex(torch.randn(3, 4), torch.randn(3, 4))
output_tensor = torch.view_as_real(input_tensor)

assert output_tensor.shape == (3, 4, 2)
assert output_tensor.dtype == torch.float32
assert output_tensor.requires_grad == input_tensor.requires_grad
assert torch.equal(output_tensor[..., 0], input_tensor.real)
assert torch.equal(output_tensor[..., 1], input_tensor.imag)

# Boundary value mutation: use inf, -inf, nan in complex input
input_tensor_inf = torch.complex(torch.full((3, 4), float('inf')), torch.full((3, 4), float('-inf')))
output_tensor_inf = torch.view_as_real(input_tensor_inf)

assert output_tensor_inf.shape == (3, 4, 2)
assert output_tensor_inf.dtype == torch.float32
assert output_tensor_inf.requires_grad == input_tensor_inf.requires_grad
assert torch.equal(output_tensor_inf[..., 0], input_tensor_inf.real)
assert torch.equal(output_tensor_inf[..., 1], input_tensor_inf.imag)

# Boundary value mutation: use nan in complex input
input_tensor_nan = torch.complex(torch.full((3, 4), float('nan')), torch.full((3, 4), 0.0))
output_tensor_nan = torch.view_as_real(input_tensor_nan)

assert output_tensor_nan.shape == (3, 4, 2)
assert output_tensor_nan.dtype == torch.float32
assert output_tensor_nan.requires_grad == input_tensor_nan.requires_grad
assert torch.equal(torch.isnan(output_tensor_nan[..., 0]), torch.isnan(input_tensor_nan.real))
assert torch.equal(torch.isnan(output_tensor_nan[..., 1]), torch.isnan(input_tensor_nan.imag))

# Boundary value mutation: use zero and one as real/imag parts
input_tensor_zero = torch.complex(torch.zeros(3, 4), torch.ones(3, 4))
output_tensor_zero = torch.view_as_real(input_tensor_zero)

assert output_tensor_zero.shape == (3, 4, 2)
assert output_tensor_zero.dtype == torch.float32
assert output_tensor_zero.requires_grad == input_tensor_zero.requires_grad
assert torch.equal(output_tensor_zero[..., 0], input_tensor_zero.real)
assert torch.equal(output_tensor_zero[..., 1], input_tensor_zero.imag)

# Boundary value mutation: use extreme integers
input_tensor_extreme = torch.complex(torch.full((3, 4), float(2**63 - 1)), torch.full((3, 4), float(-2**31)))
output_tensor_extreme = torch.view_as_real(input_tensor_extreme)

assert output_tensor_extreme.shape == (3, 4, 2)
assert output_tensor_extreme.dtype == torch.float32
assert output_tensor_extreme.requires_grad == input_tensor_extreme.requires_grad
assert torch.equal(output_tensor_extreme[..., 0], input_tensor_extreme.real)
assert torch.equal(output_tensor_extreme[..., 1], input_tensor_extreme.imag)
