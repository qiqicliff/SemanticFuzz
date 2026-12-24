import torch
import torch.fx

class SimpleModule(torch.nn.Module):
    def forward(self, x):
        return torch.relu(x + 1)

module = SimpleModule()
sample = torch.randn(3, 4)
graph_module = torch.fx.symbolic_trace(module)
result = graph_module(sample)
expected = torch.relu(sample + 1)
assert torch.allclose(result, expected)
assert "relu" in graph_module.graph.python_code("self").src
print(graph_module.graph)
print(result.shape)
