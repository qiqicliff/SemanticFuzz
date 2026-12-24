import torch
import torch.fx

class SimpleModule(torch.nn.Module):
    def forward(self, x, params):
        bias = params["bias"]
        return torch.relu(x + bias)

module = SimpleModule()
concrete = {"params": {"bias": torch.tensor(1.0)}}
traced = torch.fx.symbolic_trace(module, concrete_args=concrete)
data = torch.randn(3, 4)
result = traced(data)
expected = torch.relu(data + 1.0)
assert torch.allclose(result, expected)
print("OK")
print(traced.code)
