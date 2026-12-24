import torch
from torch.distributions.transforms import ExpTransform
transform = ExpTransform(cache_size=2)
inputs = torch.tensor([0.0, 1.0, 2.0])
outputs = transform(inputs)
inverse = transform.inv(outputs)
assert torch.allclose(inverse, inputs)
new_input = torch.tensor([3.0])
new_output = transform(new_input)
cached_output = transform._cache.y
print("outputs:", outputs)
print("cached_output:", cached_output)
