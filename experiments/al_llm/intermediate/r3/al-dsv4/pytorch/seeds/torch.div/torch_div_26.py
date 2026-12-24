import torch

a = torch.tensor([[10.0, 20.0], [30.0, 40.0]], dtype=torch.float32)
b = torch.tensor([4.0, 5.0], dtype=torch.float32)

result = torch.div(a, b)
expected = torch.tensor([[2.5, 4.0], [7.5, 8.0]], dtype=torch.float32)
assert torch.allclose(result, expected)

print("broadcast division result:")
print(result)

floor_result = torch.div(a, b, rounding_mode="floor")
expected_floor = torch.tensor([[2.0, 4.0], [7.0, 8.0]], dtype=torch.float32)
assert torch.equal(floor_result, expected_floor)

print("broadcast floor division result:")
print(floor_result)

c = torch.tensor([[-9.0, -8.0], [7.0, 6.0]], dtype=torch.float32)
d = torch.tensor([2.0, -3.0], dtype=torch.float32)
trunc_result = torch.div(c, d, rounding_mode="trunc")
print("broadcast trunc result:", trunc_result)
