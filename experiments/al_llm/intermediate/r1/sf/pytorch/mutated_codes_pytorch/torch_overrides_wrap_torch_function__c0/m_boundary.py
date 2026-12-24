import torch

def dummy_func(*args, **kwargs):
    return args[0]

wrapped_func = torch.overrides.wrap_torch_function(dummy_func, "add")
result = wrapped_func(torch.tensor([float('inf')]), torch.tensor([float('-inf')]))
assert callable(wrapped_func)
assert isinstance(result, torch.Tensor)
assert result.shape == torch.tensor([float('inf')]).shape
assert result.dtype == torch.tensor([float('inf')]).dtype
