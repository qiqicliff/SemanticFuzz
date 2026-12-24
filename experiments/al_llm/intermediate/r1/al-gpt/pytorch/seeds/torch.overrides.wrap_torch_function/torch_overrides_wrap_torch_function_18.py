import torch
def choose_first(*args, **kwargs):
    return args[0]
wrapped = torch.overrides.wrap_torch_function(choose_first, "choose_first")
first = torch.tensor([[1, 2], [3, 4]], dtype=torch.int64)
second = torch.tensor([[9, 8], [7, 6]], dtype=torch.int64)
result = wrapped(first, second, ignored=True)
assert callable(wrapped)
assert isinstance(result, torch.Tensor)
assert torch.equal(result, first)
assert result is first
assert result.shape == (2, 2)
assert result.dtype == torch.int64
assert result.ndim == 2
assert not torch.equal(result, second)
