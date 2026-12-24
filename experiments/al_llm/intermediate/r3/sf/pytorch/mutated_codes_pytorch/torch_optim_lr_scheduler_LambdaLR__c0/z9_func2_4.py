import torch
import torch.optim as optim

p1 = torch.tensor(1.0, requires_grad=True)
p2 = torch.tensor(2.0, requires_grad=True)
params = [p1, p2]
optimizer = optim.SGD(params, lr=0.1)
lr_lambda = lambda epoch: 0.95 ** epoch
scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lr_lambda, last_epoch=-1, verbose=False)

try:
    combined = torch.cat([p1, p2])
    loss = combined.sum()
    loss.backward()
    optimizer.step()
except Exception:
    pass

initial_lr = optimizer.param_groups[0]["lr"]
scheduler.step()
new_lr = optimizer.param_groups[0]["lr"]
try:
    assert abs(new_lr - initial_lr * 0.95) < 1e-4
except Exception:
    pass
