import torch

input_data = torch.tensor([[1.0, float('nan'), 3.0], [4.0, 5.0, float('nan')]])
result = torch.nanmean(input_data, dim=1, keepdim=False, dtype=torch.float32)
expected = torch.tensor([2.0, 4.5])
assert torch.allclose(result, expected)
print("dim=1 result:", result)

input_data2 = torch.tensor([[float('nan'), 2.0, 4.0], [6.0, 8.0, float('nan')]])
result2 = torch.nanmean(input_data2, dim=0, keepdim=False)
expected2 = torch.tensor([6.0, 5.0, 4.0])
assert torch.allclose(result2, expected2)
print("dim=0 result:", result2)

input_data3 = torch.tensor([[[1.0, float('nan')], [3.0, 4.0]]])
result3 = torch.nanmean(input_data3, dim=2, keepdim=True)
expected3 = torch.tensor([[[1.0], [3.5]]])
assert torch.allclose(result3, expected3)
print("keepdim result shape:", result3.shape)
print("keepdim result:", result3)
