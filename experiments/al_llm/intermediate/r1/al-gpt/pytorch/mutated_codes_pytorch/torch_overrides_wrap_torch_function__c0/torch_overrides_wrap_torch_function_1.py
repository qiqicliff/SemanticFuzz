import torch
def dummy_func(*args, **kwargs):
    return args[0] + args[1] + kwargs["offset"]
wrapped_func = torch.overrides.wrap_torch_function(dummy_func, "add")
first = torch.tensor([1.0, 2.0])
second = torch.tensor([3.0, 4.0])
offset = torch.tensor([0.5, 1.5])
result = wrapped_func(first, second, offset=offset)
expected = torch.tensor([4.5, 7.5])
assert torch.equal(result, expected)
assert result.dtype == torch.float32
assert result.shape == torch.Size([2])
assert result.tolist() == [4.5, 7.5]
assert isinstance(result, torch.Tensor)
assert result is not first
