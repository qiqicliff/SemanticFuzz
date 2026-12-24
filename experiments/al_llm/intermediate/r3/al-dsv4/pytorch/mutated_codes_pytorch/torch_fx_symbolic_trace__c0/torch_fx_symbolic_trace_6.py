import torch
import torch.fx

class MaskedModule(torch.nn.Module):
    def forward(self, x, mask):
        if mask[0]:
            return x
        return -x

x = torch.randn(2, 2)
concrete_args = {"mask": [True]}
gm = torch.fx.symbolic_trace(MaskedModule(), concrete_args=concrete_args)
print(gm.code)
out = gm(x)
print(out)
assert torch.equal(out, x)
print("ok")
