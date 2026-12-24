import torch
values = torch.tensor([-3.0, -1.5, 0.0, 1.5, 3.0])
scaled = torch.special.i0e(values)
assert scaled.shape == values.shape
assert torch.allclose(scaled, torch.flip(scaled, dims=[0]))
assert torch.all(scaled > 0)
assert torch.isfinite(scaled).all()
assert torch.isclose(scaled[2], torch.tensor(1.0))
print(scaled)
print("evenness checked")
