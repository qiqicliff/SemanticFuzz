import torch
x = torch.tensor([[-100.0, -20.0, 0.0, 20.0, 100.0]])
y = torch.special.i0e(x)
assert torch.isfinite(y).all()
assert torch.allclose(y, y.flip(1), rtol=1e-5, atol=1e-6)
assert y[0, 2] == 1.0
assert torch.all(y > 0)
print(y)
