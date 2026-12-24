import torch
import torch.fx

class LoopModule(torch.nn.Module):
    def forward(self, x, n=2):
        for i in range(n):
            x = x + i
        return torch.tanh(x)

input_data = torch.randn(3, 4)
gm = torch.fx.symbolic_trace(LoopModule(), concrete_args={"n": 3})
output = gm(input_data)
assert output.shape == input_data.shape
print(gm.code)
print(gm.graph)
print(output.dtype)
print(torch.sum(output).item())
