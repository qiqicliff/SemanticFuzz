import torch

input_data = torch.randn(3, 4, 5, dtype=torch.float32, requires_grad=True)
optimizer = torch.optim.Adam([input_data], lr=0.01)

try:
    var, mean = torch.var_mean(input_data, dim=1, correction=1, keepdim=True)
except Exception:
    pass

optimizer.zero_grad()
loss = var.sum() + mean.sum()
try:
    loss.backward()
except Exception:
    pass

try:
    optimizer.step()
except Exception:
    pass
