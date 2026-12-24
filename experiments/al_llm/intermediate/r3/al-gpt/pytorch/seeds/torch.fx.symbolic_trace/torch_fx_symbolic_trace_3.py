import torch
import torch.fx

class MatrixModule(torch.nn.Module):
    def forward(self, x, weight):
        return torch.relu(torch.matmul(x, weight))

model = MatrixModule()
input_data = torch.randn(3, 2)
weight = torch.randn(2, 4)
graph_module = torch.fx.symbolic_trace(model)
output = graph_module(input_data, weight)
expected = torch.relu(torch.matmul(input_data, weight))
assert isinstance(graph_module, torch.fx.GraphModule)
assert output.shape == (3, 4)
assert torch.allclose(output, expected)
print(graph_module)
