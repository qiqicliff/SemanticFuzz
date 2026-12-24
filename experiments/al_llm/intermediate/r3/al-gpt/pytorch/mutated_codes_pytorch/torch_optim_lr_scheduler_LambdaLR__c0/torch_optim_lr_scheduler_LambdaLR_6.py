import torch
import torch.optim as optim

parameter = torch.tensor(3.0, requires_grad=True)
optimizer = optim.SGD([parameter], lr=0.3)
def decay(epoch):
    return 1.0 / (epoch + 1)
scheduler = optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=decay, last_epoch=-1, verbose=False)
observed = []
for epoch in range(5):
    observed.append(float(optimizer.param_groups[0]["lr"]))
    optimizer.zero_grad()
    parameter.grad = torch.tensor(1.0)
    optimizer.step()
    scheduler.step()
assert observed[0] == 0.3
assert abs(observed[1] - 0.15) < 1e-8
assert abs(observed[2] - 0.1) < 1e-8
assert observed == sorted(observed, reverse=True)
