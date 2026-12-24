import torch
import torch.fx

def double_relu(x):
    return torch.relu(torch.mul(x, 2))

input_data = torch.randn(3, 4)
gm = torch.fx.symbolic_trace(double_relu)
print(gm)
print(gm.code)

with torch.no_grad():
    out = gm(input_data)
expected = torch.relu(input_data * 2)
assert torch.allclose(out, expected)
print(out.shape)
print("done")
