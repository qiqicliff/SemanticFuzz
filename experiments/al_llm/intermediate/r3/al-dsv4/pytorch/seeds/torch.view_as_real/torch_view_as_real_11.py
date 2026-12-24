import torch
torch.manual_seed(7)
real = torch.randn(2, 3, 4)
imag = torch.randn(2, 3, 4)
z = torch.complex(real, imag)
out = torch.view_as_real(z)
assert out.shape == (2, 3, 4, 2)
assert out.dtype == torch.float32
assert torch.equal(out[..., 0], real)
assert torch.equal(out[..., 1], imag)
assert out.size(-1) == 2
print(out.shape)
print(out)
