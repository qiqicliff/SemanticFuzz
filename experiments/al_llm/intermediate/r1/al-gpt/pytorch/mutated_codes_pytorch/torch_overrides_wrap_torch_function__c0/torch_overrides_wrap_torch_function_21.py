import torch
class InterceptTensor(torch.Tensor):
    @classmethod
    def __torch_function__(cls, func, types, args=(), kwargs=None):
        return ("intercepted", func.__name__)
base = torch.tensor([3.0])
proxy = torch.Tensor._make_subclass(InterceptTensor, base, False)
def identity(*args, **kwargs):
    return args[0]
wrapped = torch.overrides.wrap_torch_function(identity, "demo")
result = wrapped(proxy)
assert result[0] == "intercepted"
assert result[1] == "identity"
assert callable(wrapped)
ordinary = wrapped(torch.tensor([4.0]))
assert isinstance(ordinary, torch.Tensor)
assert torch.equal(ordinary, torch.tensor([4.0]))
