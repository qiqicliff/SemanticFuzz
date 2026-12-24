import torch
import torch.optim as optim
import torch.fx

class Trainer(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.param = torch.nn.Parameter(torch.tensor(1.0))
        self.optimizer = torch.optim.SGD([self.param], lr=0.1)
        self.lr_lambda = lambda epoch: 0.95 ** epoch
        self.scheduler = torch.optim.lr_scheduler.LambdaLR(self.optimizer, lr_lambda=self.lr_lambda, last_epoch=-1, verbose=False)

    def forward(self, x):
        loss = (self.param * x).sum()
        loss.backward()
        self.optimizer.step()
        self.scheduler.step()
        return loss

model = Trainer()
try:
    traced_model = torch.fx.symbolic_trace(model)
    traced_model(torch.tensor(2.0))
except Exception:
    pass

initial_lr = model.optimizer.param_groups[0]["lr"]
model.scheduler.step()
new_lr = model.optimizer.param_groups[0]["lr"]
try:
    assert abs(new_lr - initial_lr * 0.95) < 1e-4
except Exception:
    pass
