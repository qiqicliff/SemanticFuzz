import torch
values = torch.tensor([[1.0, float("nan"), 5.0],
                       [float("nan"), 7.0, 9.0]])
output = torch.empty(2, dtype=torch.float32)
returned = torch.nanmean(values, dim=1, keepdim=False,
                         dtype=torch.float32, out=output)
expected = torch.tensor([3.0, 8.0], dtype=torch.float32)
assert returned is output
assert output.dtype == torch.float32
assert output.shape == torch.Size([2])
assert torch.allclose(output, expected)
assert output[0].item() == 3.0
assert output[1].item() == 8.0
assert not torch.isnan(output).any()
second = torch.nanmean(values, dim=1, out=output)
assert torch.allclose(second, expected)
assert second.data_ptr() == output.data_ptr()
print("out tensor:", output)
print("returned shares storage:", returned.data_ptr() == output.data_ptr())
print("nanmean out passed")
