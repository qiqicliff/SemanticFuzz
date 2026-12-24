import torch
import torch.fx

class SimpleModule(torch.nn.Module):
    def forward(self, x):
        y = torch.relu(x + 1)
        return y

module = SimpleModule()
input_data = torch.randn(3, 4)
graph_module = torch.fx.symbolic_trace(module)
output = graph_module(input_data)
assert isinstance(graph_module, torch.fx.GraphModule)
assert output.shape == input_data.shape
reference = module(input_data)
assert torch.allclose(output, reference)
assert len(list(graph_module.graph.nodes)) > 0
print(graph_module.graph)
