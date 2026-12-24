import torch
import torch.nn as nn
import torch.optim as optim

input_tensor = torch.tensor([1, -2, 3, 0], dtype=torch.int32)

class BitwiseNet(nn.Module):
    def __init__(self):
        super(BitwiseNet, self).__init__()
        self.weight = nn.Parameter(torch.randn(4, 4, dtype=torch.float32))
    
    def forward(self, x):
        x = x.float()  # 转为浮点以适配线性层
        x = torch.matmul(x, self.weight)
        x = torch.bitwise_not(x.to(torch.int32))  # 回转整型做位非
        return x

model = BitwiseNet()
optimizer = optim.Adam(model.parameters(), lr=0.01)

try:
    output = model(input_tensor)
except Exception:
    pass

try:
    loss = output.sum()
    loss.backward()
    optimizer.step()
except Exception:
    pass
