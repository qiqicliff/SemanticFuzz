import torch
class OverrideTensor(torch.Tensor):
    @staticmethod
    def __new__(cls, value):
        return torch.Tensor._make_subclass(cls, value, value.requires_grad)
    @classmethod
    def __torch_function__(cls, func, types, args=(), kwargs=None):
        if func.__name__ == "dummy_func":
            return torch.tensor([-7.0])
        return super().__torch_function__(func, types, args, kwargs)
def dummy_func(*args, **kwargs):
    return args[0] + 100
wrapped_func = torch.overrides.wrap_torch_function(dummy_func, "override")
source = OverrideTensor(torch.tensor([3.0]))
result = wrapped_func(source)
assert isinstance(result, torch.Tensor)
assert not isinstance(result, OverrideTensor)
torch.testing.assert_close(result, torch.tensor([-7.0]))
