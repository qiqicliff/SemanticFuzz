import torch
import torch.optim as optim
def decay(epoch):
    return 1.0 / (epoch + 1)
parameter = torch.tensor(3.0, requires_grad=True)
optimizer = optim.Adam([parameter], lr=0.03)
scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=decay, last_epoch=-1, verbose=False)
values = []
for epoch in range(5):
    optimizer.zero_grad()
    objective = (parameter - 1.0) ** 2
    objective.backward()
    optimizer.step()
    scheduler.step()
    values.append(optimizer.param_groups[0]["lr"])
print("learning_rates", values)
print("parameter", parameter.item())
print("epoch", scheduler.last_epoch)
