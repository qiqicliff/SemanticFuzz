import torch
import torch.fx

class ScaleModule(torch.nn.Module):
    def forward(self, payload, use_bias=True):
        values = payload["values"]
        if use_bias:
            return values * 2 + 3
        return values * 2

payload = {"values": torch.randn(2, 5)}
graph_module = torch.fx.symbolic_trace(
    ScaleModule(),
    concrete_args={"use_bias": True},
)
output = graph_module(payload)
print(graph_module.graph)
print(output)
