import torch
base = torch.arange(-12, 12, dtype=torch.int64).reshape(4, 6)
input_tensor = base.t()
assert not input_tensor.is_contiguous()
result = torch.bitwise_not(input_tensor)
assert torch.equal(result, -input_tensor - 1)
storage = torch.empty((4, 6), dtype=torch.int64)
out = storage.t()
assert not out.is_contiguous()
returned = torch.bitwise_not(input_tensor, out=out)
assert returned is out
assert torch.equal(out, result)
empty = torch.empty((2, 0, 3), dtype=torch.int16)
assert torch.bitwise_not(empty).shape == empty.shape
assert torch.bitwise_not(empty).dtype == empty.dtype
print("noncontiguous and empty tests passed")
