import torch

input_data = torch.tensor([[float('nan'), 2.0], [3.0, float('nan')], [5.0, 6.0]])
result = torch.nanmean(input_data, dim=0, keepdim=True)
expected = torch.tensor([[4.0, 4.0]], dtype=torch.float32)
assert result.shape == (1, 2)
assert torch.allclose(result, expected)
print("test2 dim0 keepdim:", result)

out_tensor = torch.empty(2, dtype=torch.float32)
returned = torch.nanmean(input_data, dim=1, keepdim=False, out=out_tensor)
assert returned is out_tensor
assert torch.allclose(out_tensor, torch.tensor([2.0, 3.0, 5.5]))
print("test2 out:", out_tensor)

scalar_data = torch.tensor([1.0, float('nan'), 3.0])
scalar_result = torch.nanmean(scalar_data)
assert torch.allclose(scalar_result, torch.tensor(2.0))
assert scalar_result.dtype == torch.float32
print("test2 scalar-like:", scalar_result)
print("test2 done")
