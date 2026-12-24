import torch
x = torch.tensor([True, False, False], dtype=torch.bool)
out = torch.empty_like(x)
returned = torch.bitwise_not(x, out=out)
expected = torch.tensor([False, True, True], dtype=torch.bool)
assert returned is out
assert torch.equal(out, expected)
assert out.dtype == x.dtype
assert out.shape == x.shape
assert out.device == x.device
assert torch.equal(torch.bitwise_not(out), x)
assert bool(out[1])
assert bool(out[2])
assert not bool(out[0])
assert out.numel() == 3
assert out.is_contiguous()
assert torch.equal(returned, expected)
print("out parameter passed")
