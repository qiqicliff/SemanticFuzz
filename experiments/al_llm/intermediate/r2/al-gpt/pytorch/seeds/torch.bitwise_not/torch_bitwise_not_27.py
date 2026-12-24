import torch

base = torch.arange(24, dtype=torch.int64).reshape(4, 6)
x = base[:, ::2]
assert not x.is_contiguous()
result = torch.bitwise_not(x)
assert torch.equal(result, -x - 1)
assert result.shape == (4, 3)
storage = torch.full((4, 6), 99, dtype=torch.int64)
out = storage[:, ::2]
returned = torch.bitwise_not(x, out=out)
assert returned is out
assert torch.equal(out, result)
assert torch.all(storage[:, 1::2] == 99).item()
assert torch.bitwise_not(torch.empty((0, 3), dtype=torch.int64)).shape == (0, 3)
print("strided and empty tensor tests passed")
