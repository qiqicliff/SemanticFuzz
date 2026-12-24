import torch
import torch.nn.functional as F
from torch import nn
from torch.optim import Adam

class SimpleModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.linear = nn.Linear(3, 3)

    def forward(self, x):
            return F.softmax(self.linear(x), dim=1)

input_data = torch.tensor([[1.0, 2.0, 3.0], [2.0, 3.0, 4.0]], dtype=torch.float32)
target = torch.tensor([0, 1], dtype=torch.long)

model = SimpleModel()
optimizer = Adam(model.parameters(), lr=0.01)

try:
    output = model(input_data)
except Exception:
    pass

try:
    loss = F.cross_entropy(output, target)
    loss.backward()
    optimizer.step()
except Exception:
    pass
