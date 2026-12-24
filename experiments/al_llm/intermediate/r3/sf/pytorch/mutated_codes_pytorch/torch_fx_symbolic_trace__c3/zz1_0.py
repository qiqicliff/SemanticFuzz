import torch
import torch.fx


class SimpleModule(torch.nn.Module):

    def forward(self, x, y):
        return torch.relu(x + y)


input_x = torch.randn(9223372036854775807, 4)
input_y = torch.randn(3, 4)
gm = torch.fx.symbolic_trace(SimpleModule(), concrete_args={'y': torch.fx.PH})
assert isinstance(gm, torch.fx.GraphModule)
assert len(gm.graph.nodes) > 0
result = gm(input_x, input_y)
assert result.shape == input_x.shape
assert result.dtype == input_x.dtype
assert result.min() >= 0
