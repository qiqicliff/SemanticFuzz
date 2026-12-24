import torch
from torch.distributions.transforms import ExpTransform
import torch.nn as nn

class ExpLayer(nn.Module):
    def __init__(self):
        super().__init__()
        self.transform = ExpTransform(cache_size=1)
    
    def forward(self, x):
        return self.transform(x)

x = torch.tensor([1.0, 2.0, -1.0], dtype=torch.float32, requires_grad=True)
model = ExpLayer()
optimizer = torch.optim.Adam(model.parameters(), lr=0.01)

try:
    y = model(x)
    loss = y.sum()
    loss.backward()
    optimizer.step()
except Exception:
    pass
