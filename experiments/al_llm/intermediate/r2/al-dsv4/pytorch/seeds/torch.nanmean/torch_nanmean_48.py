import torch

nan_data = torch.tensor([[float('nan'), float('nan')], [float('nan'), float('nan')]])
result = torch.nanmean(nan_data)
assert torch.isnan(result)
print("test4 all nan:", result)
assert result.dtype == torch.float32
print("test4 nan dtype ok")

part_data = torch.tensor([[float('nan'), 2.0], [3.0, float('nan')]])
result_dim0 = torch.nanmean(part_data, dim=0)
expected_dim0 = torch.tensor([3.0, 2.0])
assert torch.allclose(result_dim0, expected_dim0)
print("test4 dim0:", result_dim0)

result_dim1 = torch.nanmean(part_data, dim=1, keepdim=True)
expected_dim1 = torch.tensor([[2.0], [3.0]])
assert result_dim1.shape == (2, 1)
assert torch.allclose(result_dim1, expected_dim1)
print("test4 dim1 keepdim:", result_dim1)
print("test4 done")
