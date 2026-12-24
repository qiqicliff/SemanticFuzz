import torch

a = torch.tensor([[1.0, 2.0], [3.0, 4.0]])
b = torch.tensor([0.5, 1.5])
result = torch.logaddexp(a, b)
expected = torch.log(torch.exp(a) + torch.exp(b))
print(result)
print(expected)
assert torch.allclose(result, expected)

out = torch.empty_like(result)
torch.logaddexp(a, b, out=out)
print(out)
assert torch.equal(result, out)

print("broadcast shape:", result.shape)
print("a dtype:", a.dtype)
print("b dtype:", b.dtype)
print("result dtype:", result.dtype)
print("out shape:", out.shape)

print("all assertions passed")
print("done")
