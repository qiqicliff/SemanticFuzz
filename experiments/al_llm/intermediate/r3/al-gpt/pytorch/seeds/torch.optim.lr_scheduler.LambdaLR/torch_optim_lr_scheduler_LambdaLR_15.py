import torch
import torch.optim as optim

class Decay:
    def __call__(self, epoch):
        return 1.0 / (epoch + 1)

param = torch.tensor(1.0, requires_grad=True)
optimizer = optim.SGD([param], lr=0.1)
decay = Decay()
scheduler = optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=decay)
assert abs(optimizer.param_groups[0]["lr"] - 0.1) < 1e-12
for _ in range(2):
    optimizer.step()
    scheduler.step()
assert abs(optimizer.param_groups[0]["lr"] - (0.1 / 3)) < 1e-12
assert scheduler.state_dict()["last_epoch"] == 2
print(optimizer.param_groups[0]["lr"])
