import torch
import torch.fx

class SimpleModule(torch.nn.Module):
    def forward(self, x, enabled=True):
        if enabled:
            return torch.relu(x + 1)
        return x

module = SimpleModule()
graph_module = torch.fx.symbolic_trace(
    module,
    concrete_args={"enabled": True},
)
input_data = torch.randn(3, 4)
result = graph_module(input_data)
print(graph_module.graph)
print(result.shape)
