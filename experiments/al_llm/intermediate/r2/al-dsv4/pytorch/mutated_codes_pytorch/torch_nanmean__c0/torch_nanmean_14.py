import torch

input_data = torch.tensor([[float('nan'), 2.0, 4.0], [6.0, float('nan'), 8.0]])
result = torch.nanmean(input_data)
expected = torch.tensor(5.0)
assert torch.allclose(result, expected)
print("global nanmean:", result)

input_data2 = torch.tensor([[1.0, float('nan')], [3.0, 5.0]])
result2 = torch.nanmean(input_data2, dim=0, keepdim=True)
expected2 = torch.tensor([[2.0, 5.0]])
assert torch.allclose(result2, expected2)
print("keepdim dim=0:", result2)

input_data3 = torch.tensor([[[float('nan'), 2.0], [3.0, 4.0]], [[5.0, 6.0], [float('nan'), 7.0]]])
result3 = torch.nanmean(input_data3, dim=(1, 2), keepdim=False)
expected3 = torch.tensor([3.0, 6.0])
assert torch.allclose(result3, expected3)
print("multi-dim result:", result3)
print("done")
