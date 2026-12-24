import torch
import torch.fx

class SimpleModule(torch.nn.Module):
    def forward(self, x):
        return torch.relu(x + 1)

model = SimpleModule()
input_data = torch.randn(3, 4)
graph_module = torch.fx.symbolic_trace(model)
output = graph_module(input_data)
expected = torch.relu(input_data + 1)
assert isinstance(graph_module, torch.fx.GraphModule)
assert torch.allclose(output, expected)
print(graph_module)
