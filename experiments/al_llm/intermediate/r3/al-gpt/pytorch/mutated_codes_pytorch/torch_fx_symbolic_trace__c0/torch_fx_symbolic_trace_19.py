import torch
import torch.fx

class Module(torch.nn.Module):
    def forward(self, x, shift):
        return torch.relu(x - shift)

module = Module()
graph = torch.fx.symbolic_trace(module, concrete_args={"shift": 4.0})
x = torch.randn(3, 2)
output_a = graph(x, 4.0)
output_b = graph(x, 12.0)
assert torch.allclose(output_a, output_b)
assert torch.allclose(output_a, torch.relu(x - 4.0))
assert isinstance(graph, torch.fx.GraphModule)
assert graph.graph is not None
print("concrete shift ignored")
