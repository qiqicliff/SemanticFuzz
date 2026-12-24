import torch
import torch.fx

class Module(torch.nn.Module):
    def forward(self, x, bias):
        return torch.sigmoid(x + bias)

module = Module()
graph = torch.fx.symbolic_trace(module, concrete_args={"bias": 1.5})
x = torch.randn(2, 5)
result_a = graph(x, 1.5)
result_b = graph(x, -7.0)
expected = torch.sigmoid(x + 1.5)
assert torch.allclose(result_a, result_b)
assert torch.allclose(result_a, expected)
assert isinstance(graph, torch.fx.GraphModule)
print("concrete bias ignored")
