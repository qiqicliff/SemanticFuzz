import torch

torch.manual_seed(1)

class Model(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.linear = torch.nn.Linear(4, 2)

    def forward(self, x):
        return self.linear(x)

model = Model()
opt = torch.optim.SGD(model.parameters(), lr=0.1)

for _ in range(2):
    data = torch.randn(3, 4)
    target = torch.randn(3, 2)
    pred = model(data)
    loss = ((pred - target) ** 2).mean()
    torch.autograd.grad_mode.set_multithreading_enabled(True)
    opt.zero_grad()
    loss.backward()
    torch.autograd.grad_mode.set_multithreading_enabled(False)
    opt.step()

assert model.linear.weight.grad is not None
print(loss.item())
