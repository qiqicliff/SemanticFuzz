import torch
import torch.nn.functional as F

x = torch.linspace(-2.0, 2.0, steps=5)

y = F.tanhshrink(x)


for i in range(x.shape[0]):

    print(x[i].item(), y[i].item())
