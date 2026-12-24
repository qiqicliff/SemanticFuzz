import torch
from torch.distributions.transforms import ExpTransform
transform = ExpTransform(cache_size=1)
x = torch.tensor(-1.0)
y = transform(x)
assert y.item() == torch.exp(torch.tensor(-1.0)).item()
z = transform.inv(y)
assert z.item() == x.item()
print("x:", x.item())
print("y:", y.item())
print("z:", z.item())
print("cache_size:", transform.cache_size)
