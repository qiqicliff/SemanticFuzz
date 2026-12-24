import torch
import torch.fx

class SimpleModule(torch.nn.Module):
    def forward(self, x, use_bias):
        if use_bias:
            return torch.relu(x + 1)
        return torch.relu(x)

input_data = torch.randn(3, 4)
module = SimpleModule()
concrete_args = {"use_bias": False}
gm = torch.fx.symbolic_trace(module, concrete_args=concrete_args)
print(gm.code)
output = gm(input_data)
print(output.shape)
print(output)
