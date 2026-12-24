import torch

def dummy_func(*args, **kwargs):
    return args[-1]

wrapped_func = torch.overrides.wrap_torch_function(dummy_func, "add")

tensor_list = [torch.tensor(1.0), torch.tensor(2.0)]

result = wrapped_func(*tensor_list)

assert callable(wrapped_func)

assert isinstance(result, torch.Tensor)
assert result.item() == 2.0
