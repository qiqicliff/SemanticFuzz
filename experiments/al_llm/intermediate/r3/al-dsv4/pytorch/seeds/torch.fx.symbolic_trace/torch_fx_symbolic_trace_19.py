import torch
import torch.fx

class ConfigModule(torch.nn.Module):
    def forward(self, x, config=None):
        if config is not None and config.get("activate", False):
            return torch.neg(x)
        return torch.sigmoid(x)

input_data = torch.randn(3, 4)
cfg = {"activate": True}
gm = torch.fx.symbolic_trace(ConfigModule(), concrete_args={"config": cfg})
output = gm(input_data)
assert output.shape == input_data.shape
print(gm.code)
print(gm.graph)
print(torch.max(output))
