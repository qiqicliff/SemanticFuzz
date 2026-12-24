import torch

input_data = torch.tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
out = torch.empty(2, dtype=torch.float32)
result = torch.nanmean(input_data, dim=1, keepdim=False, dtype=torch.float32, out=out)
expected = torch.tensor([2.0, 5.0])
assert torch.allclose(result, expected)
assert result is out
print("input_data:")
print(input_data)
print("nanmean result:")
print(result)
print("out tensor:")
print(out)
print("result shape:", result.shape)
print("row means:", result[0].item(), result[1].item())
print("done")
