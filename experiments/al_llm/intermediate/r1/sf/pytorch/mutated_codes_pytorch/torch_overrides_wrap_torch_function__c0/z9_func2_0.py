import torch
import torch.nn as nn

def dummy_func(*args, **kwargs):
    return args[0]

wrapped_func = torch.overrides.wrap_torch_function(dummy_func, "add")

class SimpleModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = nn.Parameter(torch.randn(3, 3))
    def forward(self, x):
        return wrapped_func(x, self.weight)

model = SimpleModel()
optimizer = torch.optim.SGD(model.parameters(), lr=0.01)
x = torch.randn(3, 3)

try:
    output = model(x)
except Exception:
    pass

try:
    loss = output.sum()
    loss.backward()
    optimizer.step()
except Exception:
    pass
