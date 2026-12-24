import torch
import torch.fx

class ScaleShiftModule(torch.nn.Module):
    def forward(self, x, params):
        shifted = x + params[0]
        return shifted * params[1]

input_data = torch.randn(3, 4)

gm = torch.fx.symbolic_trace(
    ScaleShiftModule(),
    concrete_args={"params": (2.0, 3.0)}
)

print(gm.code)
print(gm(input_data))
