import torch

input_data = torch.tensor([[1.0, float('nan'), 3.0], [4.0, 5.0, float('nan')]])
result = torch.nanmean(input_data, dim=1, keepdim=True, dtype=torch.float64)
expected = torch.tensor([[2.0], [4.5]], dtype=torch.float64)
assert result.dtype == torch.float64
assert torch.allclose(result, expected)
print(result)

input_data2 = torch.tensor([[float('nan'), 1.0, 2.0], [3.0, 4.0, float('nan')]])
result2 = torch.nanmean(input_data2, dim=0, keepdim=True, dtype=torch.float32)
expected2 = torch.tensor([[3.0, 2.5, 2.0]], dtype=torch.float32)
assert result2.dtype == torch.float32
assert torch.allclose(result2, expected2)
print(result2)

input_data3 = torch.tensor([[[1.0, float('nan')], [float('nan'), 2.0]]])
result3 = torch.nanmean(input_data3, dim=(1, 2), keepdim=True)
expected3 = torch.tensor([[[1.5]]])
assert torch.allclose(result3, expected3)
print(result3)
