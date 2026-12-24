import torch
import torch.fx

class PairModule(torch.nn.Module):
    def forward(self, pair, active=True):
        left, right = pair
        total = left + right
        if active:
            return torch.relu(total)
        return total

pair = (torch.randn(3, 4), torch.randn(3, 4))
graph_module = torch.fx.symbolic_trace(
    PairModule(),
    concrete_args={"active": True},
)
result = graph_module(pair)
print(graph_module.graph)
print(result.mean().item())
