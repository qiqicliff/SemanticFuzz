import torch

a = torch.tensor([[10, 20, 30], [40, 50, 60]], dtype=torch.float32)
b = torch.tensor([2, 4, 5], dtype=torch.float32)

result = torch.div(a, b)
print("broadcast result:", result)

expected = torch.tensor([[5.0, 5.0, 6.0], [20.0, 12.5, 12.0]], dtype=torch.float32)
assert torch.allclose(result, expected)

out = torch.empty_like(result)
torch.div(a, b, out=out)
assert torch.equal(out, result)

trunc_result = torch.div(a, b, rounding_mode="trunc")
print("trunc result:", trunc_result)

expected_trunc = torch.tensor([[5.0, 5.0, 6.0], [20.0, 12.0, 12.0]], dtype=torch.float32)
assert torch.allclose(trunc_result, expected_trunc)
assert trunc_result.dtype == torch.float32

print("broadcast tests passed")
