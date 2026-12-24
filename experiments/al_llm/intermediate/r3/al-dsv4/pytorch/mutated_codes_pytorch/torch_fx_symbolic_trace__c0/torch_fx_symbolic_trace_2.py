import torch
import torch.fx

def fn(x):
    return torch.sigmoid(x * 2)

gm = torch.fx.symbolic_trace(fn)
input_data = torch.randn(3)
output = gm(input_data)

assert output.shape == (3,)
assert torch.allclose(output, torch.sigmoid(input_data * 2))
assert isinstance(gm, torch.fx.GraphModule)

print("function traced")
print(gm.code)
print(gm.graph)
