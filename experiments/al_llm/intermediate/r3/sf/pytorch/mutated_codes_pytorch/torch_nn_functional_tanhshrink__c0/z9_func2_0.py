import torch
import torch.nn.functional as F

input_data = torch.tensor([[-1.0, 0.0, 1.0], [0.5, -0.5, 2.0]], dtype=torch.float32, requires_grad=True)
model = torch.nn.Linear(3, 1)
optimizer = torch.optim.SGD(model.parameters(), lr=0.01)

try:
    output = F.tanhshrink(input_data)
    pred = model(output)
    loss = pred.sum()
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
except Exception:
    pass
