import torch
a = torch.randn(2, 3, dtype=torch.float64)
b = torch.randn(2, 3, dtype=torch.float64)
z = torch.complex(a, b)
out = torch.view_as_real(z)
assert out.dtype == torch.float64
assert out.shape == (2, 3, 2)
assert out[..., 0].dtype == torch.float64
assert torch.allclose(out[..., 0], a)
assert torch.allclose(out[..., 1], b)
print(out.shape)
print(out.dtype)
print(out)
