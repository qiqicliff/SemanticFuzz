import torch
import torch.fx

class Module(torch.nn.Module):
    def forward(self, x, scale):
        return torch.relu(x * scale)

module = Module()
graph = torch.fx.symbolic_trace(module, concrete_args={"scale": 2.0})
x = torch.randn(3, 4)
first = graph(x, 2.0)
second = graph(x, 9.0)
assert torch.allclose(first, second)
assert torch.allclose(first, torch.relu(x * 2.0))
assert len(list(graph.graph.nodes)) > 0
assert isinstance(graph, torch.fx.GraphModule)
print("concrete scale ignored")
