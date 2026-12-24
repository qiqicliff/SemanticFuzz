import torch
import torch.fx

class ModeModule(torch.nn.Module):
    def forward(self, x, training=True):
        if training:
            return torch.relu(x)
        return torch.sigmoid(x)

module = ModeModule()
sample = torch.randn(4, 4)
graph_module = torch.fx.symbolic_trace(
    module,
    concrete_args={"training": False},
)
result = graph_module(sample)
expected = torch.sigmoid(sample)
assert torch.allclose(result, expected)
assert "sigmoid" in graph_module.code
print(result.min().item(), result.max().item())
