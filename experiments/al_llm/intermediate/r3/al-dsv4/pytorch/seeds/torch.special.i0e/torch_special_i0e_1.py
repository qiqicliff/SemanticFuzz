import torch
input_data = torch.tensor([[0.0, 0.5], [1.0, 2.0]])
output = torch.empty_like(input_data)
result = torch.special.i0e(input_data, out=output)
print("Result:", result)
print("Same object:", result is output)
print("Values:", output)
print("Shape:", output.shape)
assert result is output
assert torch.equal(result, output)
print("OK")
