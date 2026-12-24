import torch
import torch.fx
class SimpleModule(torch.nn.Module):
    def forward(self, x):
        return torch.relu(x + 1)
input_data = torch.randn(3, 4)
gm = torch.fx.symbolic_trace(SimpleModule())
output = gm(input_data)
expected = torch.relu(input_data + 1)
torch.testing.assert_close(output, expected)
print(type(gm).__name__)
print(output.shape)
print(gm.graph)
