import torch
import torch.fx

def operation(x, factor):
    return torch.tanh(x * factor)

graph = torch.fx.symbolic_trace(operation, concrete_args={"factor": 3.0})
x = torch.randn(4)
output_a = graph(x, 3.0)
output_b = graph(x, 0.25)
expected = torch.tanh(x * 3.0)
assert torch.allclose(output_a, output_b)
assert torch.allclose(output_a, expected)
assert isinstance(graph, torch.fx.GraphModule)
assert len(list(graph.graph.nodes)) >= 3
print("callable factor ignored")
