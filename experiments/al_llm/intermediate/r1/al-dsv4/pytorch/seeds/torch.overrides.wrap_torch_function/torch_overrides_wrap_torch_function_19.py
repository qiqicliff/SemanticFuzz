import torch

def double_func(*args, **kwargs):
    return args[0] * 2

wrapped_func = torch.overrides.wrap_torch_function(double_func, "relu")
input_tensor = torch.tensor([5.0])
result = wrapped_func(input_tensor)
assert callable(wrapped_func)
assert isinstance(result, torch.Tensor)
assert torch.equal(result, torch.tensor([10.0]))
assert result.item() == 10.0
assert result.shape == (1,)
assert result.dtype == torch.float32
assert result.device.type == "cpu"
