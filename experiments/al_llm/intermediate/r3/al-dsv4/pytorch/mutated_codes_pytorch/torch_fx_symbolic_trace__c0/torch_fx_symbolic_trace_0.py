import torch
import torch.fx

class SimpleModule(torch.nn.Module):
    def forward(self, x):
        return torch.relu(x + 1)

input_data = torch.randn(3, 4)
root = SimpleModule()
gm = torch.fx.symbolic_trace(root)
output = gm(input_data)

assert output.shape == (3, 4)
assert isinstance(gm, torch.fx.GraphModule)
print("tracing succeeded")
print(gm.code)
