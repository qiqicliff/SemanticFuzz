import torch
x = torch.complex(torch.randn(2, 5), torch.randn(2, 5))
x = x.to(torch.complex64)
y = torch.view_as_real(x)
assert y.shape == (2, 5, 2)
assert y.dtype == torch.float32
assert y.is_contiguous()
r = x.real
i = x.imag
assert torch.equal(y[..., 0], r)
assert torch.equal(y[..., 1], i)
print("shape:", y.shape)
print("test2 passed")
