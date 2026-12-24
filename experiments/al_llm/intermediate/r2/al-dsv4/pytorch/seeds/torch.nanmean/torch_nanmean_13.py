import torch

input_data = torch.tensor([[1.0, float('nan'), 3.0], [4.0, 5.0, float('nan')]], dtype=torch.float64)
out = torch.empty(3, dtype=torch.float64)
result = torch.nanmean(input_data, dim=0, keepdim=False, dtype=torch.float64, out=out)
expected = torch.tensor([2.5, 5.0, 3.0], dtype=torch.float64)
assert torch.equal(result, out)
assert torch.allclose(result, expected)
print("out is result:", result is out)
print("result:", result)

input_data2 = torch.tensor([[float('nan'), 2.0], [4.0, 6.0]])
out2 = torch.empty(2, dtype=torch.float32)
result2 = torch.nanmean(input_data2, dim=1, keepdim=False, dtype=torch.float32, out=out2)
expected2 = torch.tensor([2.0, 5.0], dtype=torch.float32)
assert torch.equal(result2, out2)
assert torch.allclose(result2, expected2)
print("result2:", result2)
shape = result2.shape
print("shape:", shape)
