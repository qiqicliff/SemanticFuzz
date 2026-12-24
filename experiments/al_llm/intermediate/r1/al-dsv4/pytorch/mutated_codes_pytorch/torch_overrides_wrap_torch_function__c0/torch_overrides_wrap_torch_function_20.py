import torch

def my_func(*args, **kwargs):
    return args[0] + args[1] + kwargs.get("c", 0)

wrapped_func = torch.overrides.wrap_torch_function(my_func, "add")
a = torch.tensor([1.0, 2.0])
b = torch.tensor([3.0, 4.0])
result = wrapped_func(a, b, c=torch.tensor([1.0, 1.0]))
assert callable(wrapped_func)
assert isinstance(result, torch.Tensor)
assert torch.equal(result, torch.tensor([5.0, 7.0]))
assert result.shape == (2,)
assert result.numel() == 2
print("result:", result)
