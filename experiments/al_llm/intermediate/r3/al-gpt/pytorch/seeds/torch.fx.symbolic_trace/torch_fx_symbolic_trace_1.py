import torch
import torch.fx

class ScaledModule(torch.nn.Module):
    def forward(self, x, scale=1):
        return torch.relu(x * scale)

model = ScaledModule()
input_data = torch.randn(2, 3)
graph_module = torch.fx.symbolic_trace(model, concrete_args={"scale": 2})
output = graph_module(input_data)
expected = torch.relu(input_data * 2)
assert isinstance(graph_module, torch.fx.GraphModule)
assert torch.allclose(output, expected)
print(graph_module)
