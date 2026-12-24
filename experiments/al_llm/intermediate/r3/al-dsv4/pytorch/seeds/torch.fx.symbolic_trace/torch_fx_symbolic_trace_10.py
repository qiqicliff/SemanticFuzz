import torch
import torch.fx

class NestedConfigModule(torch.nn.Module):
    def forward(self, x, opts):
        if opts["normalize"]:
            return x / opts["scale"]["value"]
        return x

input_data = torch.randn(3, 4)
gm = torch.fx.symbolic_trace(
    NestedConfigModule(),
    concrete_args={"opts": {"normalize": True, "scale": {"value": 2.0}}}
)

print(gm.code)
print(gm(input_data))
