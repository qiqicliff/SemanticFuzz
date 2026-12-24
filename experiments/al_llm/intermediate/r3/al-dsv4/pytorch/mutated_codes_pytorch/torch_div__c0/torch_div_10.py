import torch

a = torch.tensor([[-7.0, 8.0], [9.0, -10.0], [11.0, 12.0]])
b = torch.tensor([2.0, -3.0])
result = torch.div(a, b, rounding_mode="trunc")
print("trunc_result:", result)

out = torch.empty_like(result)
torch.div(a, b, rounding_mode="trunc", out=out)
print("out_equal:", torch.equal(result, out))

expected = torch.trunc(a / b)
print("matches_trunc:", torch.equal(result, expected))

print("shape:", result.shape)
print("dtype:", result.dtype)

assert result.shape == (3, 2)
assert result.dtype == torch.float32
assert torch.equal(result, expected)

print("trunc_ok")
print("done")
