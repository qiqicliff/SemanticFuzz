import torch
import torch.nn as nn
import torch.optim as optim

class MinModule(nn.Module):
    def __init__(self):
        super(MinModule, self).__init__()
        self.weight = nn.Parameter(torch.tensor([3.0, 1.0, 4.0, 2.0], requires_grad=True))

    def forward(self):
        min_val, _ = torch.min(self.weight, dim=0, keepdim=False)
        return min_val

model = MinModule()
optimizer = optim.Adam(model.parameters(), lr=0.1)
loss = model()
loss.backward()
optimizer.step()

try:
    min_val, min_idx = torch.min(model.weight, dim=0, keepdim=False)
except Exception:
    pass

assert min_val.shape == ()
assert min_idx.shape == ()
assert min_val.dtype == torch.float32
assert min_idx.dtype == torch.int64
