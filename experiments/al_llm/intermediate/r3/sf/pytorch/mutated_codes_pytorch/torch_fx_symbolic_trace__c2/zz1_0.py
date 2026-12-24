import torch
import torch.fx


class SimpleModule(torch.nn.Module):

    def forward(self, x):
        return torch.relu(x + 1)


input_data = torch.randn(9223372036854775807, 4)
gm = torch.fx.symbolic_trace(SimpleModule(), concrete_args={'x': input_data})
assert isinstance(gm, torch.fx.GraphModule)
assert len(gm.graph.nodes) > 0
result = gm(input_data)
assert result.shape == input_data.shape
assert result.dtype == input_data.dtype
