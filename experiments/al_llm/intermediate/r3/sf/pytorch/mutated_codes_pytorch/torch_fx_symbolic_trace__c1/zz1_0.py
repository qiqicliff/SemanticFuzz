import torch
import torch.fx


class ConditionalModule(torch.nn.Module):

    def forward(self, x):
        if x.sum() > 0:
            return x * 2
        else:
            return x + 1


input_data = torch.randn(9223372036854775807, 4)
gm = torch.fx.symbolic_trace(ConditionalModule(), concrete_args={'x': torch
    .zeros(3, 4)})
assert len(gm.graph.nodes) > 0
assert isinstance(gm, torch.fx.GraphModule)
assert gm(input_data).shape == input_data.shape
