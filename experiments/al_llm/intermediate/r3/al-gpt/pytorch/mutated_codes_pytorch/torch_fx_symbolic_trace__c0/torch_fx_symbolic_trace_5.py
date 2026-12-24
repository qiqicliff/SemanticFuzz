import torch
import torch.fx
class ConditionalModule(torch.nn.Module):
    def forward(self, x, enabled):
        if enabled:
            return torch.relu(x)
        return -x
module = ConditionalModule()
gm = torch.fx.symbolic_trace(module, concrete_args={"enabled": True})
input_data = torch.randn(3, 4)
output = gm(input_data, True)
expected = torch.relu(input_data)
torch.testing.assert_close(output, expected)
print(output.mean().item())
print(gm.graph)
