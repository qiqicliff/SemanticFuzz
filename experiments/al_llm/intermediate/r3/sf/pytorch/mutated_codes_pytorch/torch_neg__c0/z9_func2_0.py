import torch
import torch.nn as nn
import torch.optim as optim

input_tensor = torch.tensor([1.0, -2.0, 3.5, -4.2], requires_grad=True)

class NegModule(nn.Module):
    def __init__(self):
        super(NegModule, self).__init__()
    def forward(self, x):
        return torch.neg(x)

model = NegModule()
optimizer = optim.SGD(model.parameters(), lr=0.1)

try:
    output = model(input_tensor)
except Exception:
    pass

try:
    loss = output.sum()
    loss.backward()
    optimizer.step()
except Exception:
    pass
