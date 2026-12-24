import torch

input_tensor = torch.tensor([float('inf'), float('-inf'), float('nan'), 0], dtype=torch.float32)
result = torch.bitwise_not(input_tensor)
assert result.shape == input_tensor.shape
assert result.dtype == input_tensor.dtype
assert torch.all(result != input_tensor)

out_tensor = torch.empty_like(input_tensor)
torch.bitwise_not(input_tensor, out=out_tensor)
assert torch.equal(result, out_tensor)
