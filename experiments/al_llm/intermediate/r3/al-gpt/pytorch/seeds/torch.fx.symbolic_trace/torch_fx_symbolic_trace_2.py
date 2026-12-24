import torch
import torch.fx

def transform(x, bias=1):
    return torch.sigmoid(x + bias)

input_data = torch.randn(4, 5)
graph_module = torch.fx.symbolic_trace(
    transform,
    concrete_args={"bias": 3}
)
output = graph_module(input_data)
expected = torch.sigmoid(input_data + 3)
assert isinstance(graph_module, torch.fx.GraphModule)
assert torch.allclose(output, expected)
print(graph_module)
