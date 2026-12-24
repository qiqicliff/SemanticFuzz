import torch

def multiply(*args, **kwargs):
    return args[0] * args[1]

wrapped = torch.overrides.wrap_torch_function(multiply, "mul")
x = torch.tensor([[2.0, 3.0], [4.0, 5.0]])
y = torch.tensor([[1.0, 2.0], [3.0, 4.0]])
out = wrapped(x, y)
assert callable(wrapped)
assert isinstance(out, torch.Tensor)
assert torch.equal(out, torch.tensor([[2.0, 6.0], [12.0, 20.0]]))
assert out.shape == (2, 2)
assert out.dtype == torch.float32
print("out:", out)
