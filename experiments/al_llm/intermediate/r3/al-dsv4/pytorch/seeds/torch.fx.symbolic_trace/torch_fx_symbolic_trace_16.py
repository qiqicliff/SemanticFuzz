import torch
import torch.fx

class SimpleModule(torch.nn.Module):
    def forward(self, x, flag=True):
        if flag:
            return torch.relu(x + 1)
        else:
            return x - 1

input_data = torch.randn(3, 4)
gm = torch.fx.symbolic_trace(SimpleModule(), concrete_args={"flag": True})
output = gm(input_data)
print(output.shape)
print(gm.code)
assert output.shape == input_data.shape
print(gm.graph)
