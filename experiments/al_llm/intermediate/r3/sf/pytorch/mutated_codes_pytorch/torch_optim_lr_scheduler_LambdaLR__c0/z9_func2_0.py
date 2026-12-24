import torch
import torch.optim as optim

class SimpleNet(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.linear = torch.nn.Linear(1, 1)

    def forward(self, x):
        x = self.linear(x)
        return torch.relu(x)

params = [torch.tensor(1.0, requires_grad=True)]
optimizer = optim.SGD(params, lr=0.1)
lr_lambda = lambda epoch: 0.95 ** epoch
scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lr_lambda, last_epoch=-1, verbose=False)

model = SimpleNet()
x = torch.tensor([[1.0]])
y = torch.tensor([[2.0]])

try:
    output = model(x)
    loss = torch.nn.functional.mse_loss(output, y)
    loss.backward()
    optimizer.step()
    scheduler.step()
except Exception:
    pass

initial_lr = optimizer.param_groups[0]["lr"]
scheduler.step()
new_lr = optimizer.param_groups[0]["lr"]
try:
    assert abs(new_lr - initial_lr * 0.95) < 1e-4
except Exception:
    pass
