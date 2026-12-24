import torch
import torch.fx

def add_and_relu(x, y):
    return torch.relu(x + y)

input_data = torch.randn(3, 4)
gm = torch.fx.symbolic_trace(add_and_relu, concrete_args={'y': 1})
print(gm)
print(gm.code)

with torch.no_grad():
    out = gm(input_data)
expected = torch.relu(input_data + 1)
assert torch.allclose(out, expected)
print(out.shape)
print("done")
