import torch

x = torch.tensor([0, 1, 127, 128, 254, 255], dtype=torch.uint8)
expected = torch.tensor([255, 254, 128, 127, 1, 0], dtype=torch.uint8)
out = torch.empty_like(x)
result = torch.bitwise_not(x, out=out)
assert result is out
assert torch.equal(out, expected)
assert out.dtype == torch.uint8
assert torch.equal(x, torch.tensor([0, 1, 127, 128, 254, 255], dtype=torch.uint8))
alias = x.clone()
returned = torch.bitwise_not(alias, out=alias)
assert returned is alias
assert torch.equal(alias, expected)
assert torch.equal(torch.bitwise_not(alias), x)
print("unsigned and output alias tests passed")
