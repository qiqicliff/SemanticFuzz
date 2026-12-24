import torch
import torch.fx

def normalize(batch, training=True):
    values = batch["features"]
    if training:
        return torch.relu(values)
    return values

fixed_batch = {"features": torch.randn(4, 3)}
graph_module = torch.fx.symbolic_trace(
    normalize,
    concrete_args={"training": False},
)
result = graph_module(fixed_batch)
print(graph_module.graph)
print(result.size())
