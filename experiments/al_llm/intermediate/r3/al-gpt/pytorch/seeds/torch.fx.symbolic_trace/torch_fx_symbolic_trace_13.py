import torch
import torch.fx

def scaled_relu(x, scale=1.0):
    value = x * scale
    return torch.relu(value)

sample = torch.randn(2, 5)
graph_module = torch.fx.symbolic_trace(
    root=scaled_relu,
    concrete_args={"scale": 2.0},
)
result = graph_module(sample)
expected = torch.relu(sample * 2.0)
assert torch.allclose(result, expected)
assert any(node.op == "placeholder" for node in graph_module.graph.nodes)
print(result.mean().item())
