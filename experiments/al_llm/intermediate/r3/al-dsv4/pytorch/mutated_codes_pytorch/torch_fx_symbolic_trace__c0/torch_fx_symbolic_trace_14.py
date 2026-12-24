import torch
import torch.fx

class AddRelu(torch.nn.Module):
    def forward(self, x, bias):
        return torch.relu(x + bias)

input_data = torch.randn(3, 4)
gm = torch.fx.symbolic_trace(AddRelu(), concrete_args={'bias': 1})
print(gm)
print(gm.code)

with torch.no_grad():
    out = gm(input_data)
expected = torch.relu(input_data + 1)
assert torch.allclose(out, expected)
print(out.shape)
