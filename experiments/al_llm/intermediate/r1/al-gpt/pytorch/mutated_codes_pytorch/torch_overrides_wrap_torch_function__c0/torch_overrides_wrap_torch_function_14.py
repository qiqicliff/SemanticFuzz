import torch
calls = []
def dispatcher(*args, **kwargs):
    return "fallback"
wrapped = torch.overrides.wrap_torch_function(dispatcher, "custom")
class Override:
    def __torch_function__(self, func, types, args=(), kwargs=None):
        calls.append(func.__name__)
        return "override"
result = wrapped(Override(), flag=True)
assert result == "override"
assert len(calls) == 1
fallback = wrapped("plain")
assert fallback == "fallback"
assert callable(wrapped)
print(result)
