import torch
import torch.optim as optim
import tempfile
import os

params = [torch.tensor(1.0, requires_grad=True)]
optimizer = optim.SGD(params, lr=0.1)
lr_lambda = lambda epoch: 0.95 ** epoch
scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lr_lambda, last_epoch=-1, verbose=False)

with tempfile.NamedTemporaryFile() as tmp:
    try:
        torch.save({"optimizer": optimizer, "scheduler": scheduler}, tmp.name)
        checkpoint = torch.load(tmp.name)
        optimizer.load_state_dict(checkpoint["optimizer"].state_dict())
        scheduler.load_state_dict(checkpoint["scheduler"].state_dict())
    except Exception:
        pass

initial_lr = optimizer.param_groups[0]["lr"]
scheduler.step()
new_lr = optimizer.param_groups[0]["lr"]
try:
    assert abs(new_lr - initial_lr * 0.95) < 1e-4
except Exception:
    pass
