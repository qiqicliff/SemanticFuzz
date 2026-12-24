import torch
import torch.fx

class AddModule(torch.nn.Module):
    def forward(self, x, value):
        return torch.mul(x, value)

concrete = {"value": torch.tensor(2.0)}
gm = torch.fx.symbolic_trace(AddModule(), concrete_args=concrete)
input_data = torch.randn(4)
output = gm(input_data)

expected = input_data * 2.0
assert output.shape == (4,)
assert torch.allclose(output, expected)
print(output)
print(gm.code)
