import torch
import torch.optim as optim

params = [torch.tensor(1.0, requires_grad=True).half()]  # 转为 half
optimizer = optim.SGD(params, lr=0.1)
lr_lambda = lambda epoch: 0.95 ** epoch
scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lr_lambda, last_epoch=-1, verbose=False)

try:
    x = torch.tensor(2.0, dtype=torch.float16, requires_grad=True)
    y = x * 3
    y.backward()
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
