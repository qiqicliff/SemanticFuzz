import torch
import torch.fx

class SimpleModule(torch.nn.Module):
    def forward(self, x, b=2):
        return torch.relu(x + b)

input_data = torch.randn(3, 4)
gm = torch.fx.symbolic_trace(SimpleModule(), concrete_args={'b': 100})
assert isinstance(gm, torch.fx.GraphModule)
assert len(gm.graph.nodes) > 0
output = gm(input_data)
assert output.shape == input_data.shape
assert output.dtype == input_data.dtype
assert torch.all(output >= 0)