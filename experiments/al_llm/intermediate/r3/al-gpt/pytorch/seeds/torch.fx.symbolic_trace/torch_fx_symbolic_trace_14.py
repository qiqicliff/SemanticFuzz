import torch
import torch.fx

class BiasModule(torch.nn.Module):
    def forward(self, x, bias):
        return torch.relu(x + bias)

module = BiasModule()
sample = torch.randn(3, 4)
graph_module = torch.fx.symbolic_trace(
    module,
    concrete_args={"bias": torch.fx.PH},
)
result = graph_module(sample, torch.tensor(0.5))
expected = torch.relu(sample + 0.5)
assert torch.allclose(result, expected)
placeholders = [n for n in graph_module.graph.nodes if n.op == "placeholder"]
assert len(placeholders) == 2
print(graph_module.code)
