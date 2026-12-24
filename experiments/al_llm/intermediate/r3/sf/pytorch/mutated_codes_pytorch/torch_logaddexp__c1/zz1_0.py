import torch
x = torch.tensor([9223372036854775807, 9223372036854775807, 
    9223372036854775807])
y = torch.tensor([-99.0, -51.0, -2.0])
result = torch.logaddexp(x, y)
assert result.shape == x.shape
assert result.dtype == x.dtype
assert torch.all(result > torch.maximum(x, y))
assert torch.all(result <= torch.maximum(x, y) + torch.log(torch.tensor(2.0)))
