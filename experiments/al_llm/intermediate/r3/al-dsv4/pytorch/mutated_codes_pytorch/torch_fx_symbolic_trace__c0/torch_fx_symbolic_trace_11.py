import torch
import torch.fx

def simple_function(x, config):
    if config["use_tanh"]:
        return torch.tanh(x)
    return x

input_data = torch.randn(3, 4)

gm = torch.fx.symbolic_trace(
    simple_function,
    concrete_args={"config": {"use_tanh": True}}
)

print(gm.code)
print(gm(input_data))
