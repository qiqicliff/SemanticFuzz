import torch
import torch.fx

class AddBiasModule(torch.nn.Module):
    def forward(self, x, use_bias=True, bias=None):
        if use_bias and bias is not None:
            return x + bias
        return torch.relu(x)

input_data = torch.randn(3, 4)
bias = torch.ones(4)
gm = torch.fx.symbolic_trace(AddBiasModule(), concrete_args={"use_bias": True, "bias": bias})
output = gm(input_data)
assert output.shape == input_data.shape
print(gm.code)
print(gm.graph)
print(output.dtype)
