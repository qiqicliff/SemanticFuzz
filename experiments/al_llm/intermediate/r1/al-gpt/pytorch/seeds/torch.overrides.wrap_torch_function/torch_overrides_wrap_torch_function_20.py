import torch
def choose_first(*args, factor=1.0):
    return args[0] * factor
wrapped = torch.overrides.wrap_torch_function(choose_first, "demo")
left = torch.tensor([1.0, 2.0])
right = torch.tensor([8.0, 9.0])
result = wrapped(left, right)
assert callable(wrapped)
assert isinstance(result, torch.Tensor)
assert torch.equal(result, left)
scaled = wrapped(left, right, factor=2.5)
assert torch.equal(scaled, left * 2.5)
assert wrapped.__name__ == choose_first.__name__
assert wrapped(left).shape == (2,)
assert torch.equal(wrapped(right), right)
