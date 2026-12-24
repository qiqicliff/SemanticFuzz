import torch
class Marker:
    def __init__(self, value):
        self.value = value
    def __torch_function__(self, func, types, args=(), kwargs=None):
        if kwargs is None:
            kwargs = {}
        return args[0].value + len(types)
def dummy_func(*args, **kwargs):
    raise RuntimeError("dispatcher should be bypassed")
wrapped_func = torch.overrides.wrap_torch_function(dummy_func, "marker")
marker = Marker(41)
result = wrapped_func(marker)
assert result == 42
assert isinstance(result, int)
