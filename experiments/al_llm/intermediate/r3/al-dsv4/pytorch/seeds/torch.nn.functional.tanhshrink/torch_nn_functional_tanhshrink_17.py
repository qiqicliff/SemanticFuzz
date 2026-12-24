import torch
import torch.nn.functional as F

x = torch.tensor(0.0, dtype=torch.float32)
y = F.tanhshrink(x)
assert y.dim() == 0
assert y.item() == 0.0
assert torch.isclose(y, torch.zeros_like(y))
print("scalar result:", y.item())
print("expected zero:", y.item() == 0.0)
print("done")
