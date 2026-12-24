import torch
def build(value, *, offset=0):
    return value + offset
wrapped = torch.overrides.wrap_torch_function(build, "math")
tensor = torch.tensor([1.0, 2.0])
result = wrapped(tensor, offset=3)
assert result is not tensor
assert torch.equal(result, torch.tensor([4.0, 5.0]))
class Recorder:
    def __init__(self, value):
        self.value = value
    def __torch_function__(self, func, types, args=(), kwargs=None):
        return self.value
wrapped_recorder = torch.overrides.wrap_torch_function(build, "math")
recorded = wrapped_recorder(Recorder(torch.tensor([9.0])), offset=100)
assert torch.equal(recorded, torch.tensor([9.0]))
assert callable(wrapped_recorder)
print("program 4 passed")
