import torch

input_tensor = torch.tensor([4.0, 6.0, 8.0], dtype=torch.float32)
other_tensor = torch.tensor([2.0, 3.0, 4.0], dtype=torch.float32)

result = torch.div(input_tensor, other_tensor)

print("result:", result)

expected = torch.tensor([2.0, 2.0, 2.0], dtype=torch.float32)
assert torch.allclose(result, expected)

out_tensor = torch.empty_like(input_tensor)
torch.div(input_tensor, other_tensor, out=out_tensor)

assert torch.allclose(out_tensor, expected)

assert result.dtype == torch.float32
assert out_tensor.dtype == torch.float32

print("out parameter works")
print("dtype preserved")
print("done")
