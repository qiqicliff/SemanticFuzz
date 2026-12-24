import torch
import torch.fx

class MyModule(torch.nn.Module):
    def forward(self, x, y):
        if y:
            return x + 1
        return x - 1

concrete = {"y": False}
gm = torch.fx.symbolic_trace(MyModule(), concrete_args=concrete)
input_data = torch.randn(2, 2)
output = gm(input_data)

assert output.shape == input_data.shape
print(output)
print(gm.code)
