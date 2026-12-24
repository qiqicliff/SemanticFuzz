import torch
import torch.fx

class ConfigurableModule(torch.nn.Module):
    def forward(self, x, config):
        if config["use_bias"]:
            return torch.relu(x + config["bias"])
        return x

input_data = torch.randn(3, 4)
gm = torch.fx.symbolic_trace(
    ConfigurableModule(),
    concrete_args={"config": {"use_bias": True, "bias": 1.0}}
)

print(gm.code)
print(gm(input_data))
