import torch
import torch.fx
class ScaleModule(torch.nn.Module):
    def forward(self, x, factor):
        if factor > 1:
            return x * factor
        return x - factor
gm = torch.fx.symbolic_trace(
    ScaleModule(),
    concrete_args={"factor": 3},
)
input_data = torch.randn(2, 2)
output = gm(input_data, 3)
expected = input_data * 3
torch.testing.assert_close(output, expected)
print(output.sum().item())
print(gm.graph)
