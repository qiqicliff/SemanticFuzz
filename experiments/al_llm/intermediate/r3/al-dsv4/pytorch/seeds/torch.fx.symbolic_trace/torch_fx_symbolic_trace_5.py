import torch
import torch.fx

def choose(a, b, use_add):
    if use_add:
        return a + b
    return a * b

x = torch.tensor(2.0)
y = torch.tensor(3.0)
concrete_args = {"use_add": True}
gm = torch.fx.symbolic_trace(choose, concrete_args=concrete_args)
print(gm.code)
result = gm(x, y)
expected = x + y
assert torch.equal(result, expected)
print(result)
