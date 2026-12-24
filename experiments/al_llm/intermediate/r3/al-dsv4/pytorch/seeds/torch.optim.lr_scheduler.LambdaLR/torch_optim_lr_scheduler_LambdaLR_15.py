import torch
import torch.optim as optim

model_params = [torch.nn.Parameter(torch.tensor(1.0))]
optimizer = optim.Adam(model_params, lr=0.05)
def lr_lambda(epoch):
    return 0.5 ** epoch

scheduler = torch.optim.lr_scheduler.LambdaLR(
    optimizer,
    lr_lambda=lr_lambda,
    last_epoch=-1,
    verbose=False
)

for epoch in range(3):
    print(epoch, scheduler.get_last_lr())
    scheduler.step()
