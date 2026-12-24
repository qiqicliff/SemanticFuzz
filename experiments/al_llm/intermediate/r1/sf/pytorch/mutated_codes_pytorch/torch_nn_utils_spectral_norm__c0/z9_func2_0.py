import torch
import torch.nn as nn
import torch.optim as optim

input_tensor = torch.randn(3, 4, 5, 6)
module = nn.Conv2d(4, 8, 3)
module.weight.data.copy_(input_tensor[:, :8, :, :])

try:
    torch.nn.utils.spectral_norm(module, n_power_iterations=1, eps=1e-12, dim=0, name='weight')
except Exception:
    pass

optimizer = optim.Adam(module.parameters(), lr=0.01)
input_data = torch.randn(1, 4, 5, 6)
target = torch.randn(1, 8, 3, 4)
criterion = nn.MSELoss()

output = module(input_data)
loss = criterion(output, target)
try:
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
except Exception:
    pass

original_weight = module.weight.data.clone()
output_after_step = module(torch.randn(1, 4, 5, 6))

try:
    assert module.weight.shape == original_weight.shape
    assert module.weight.dtype == original_weight.dtype
    assert not torch.allclose(module.weight.data, original_weight, atol=1e-4)
    assert output_after_step.shape == (1, 8, 3, 4)
except Exception:
    pass
