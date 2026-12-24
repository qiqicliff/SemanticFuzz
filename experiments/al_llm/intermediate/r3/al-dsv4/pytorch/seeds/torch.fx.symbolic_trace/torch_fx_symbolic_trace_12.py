import torch
import torch.fx

class SimpleModule(torch.nn.Module):
    def forward(self, x):
        return torch.relu(x + 1)

input_data = torch.randn(3, 4)
gm = torch.fx.symbolic_trace(SimpleModule())
print(gm)
print(gm.code)
with torch.no_grad():
    out = gm(input_data)
print(out.shape)
expected = torch.relu(input_data + 1)
assert torch.allclose(out, expected)
print("done")
