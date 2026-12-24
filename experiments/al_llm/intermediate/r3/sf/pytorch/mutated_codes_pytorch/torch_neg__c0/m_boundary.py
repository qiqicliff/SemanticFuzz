import torch

input_tensor = torch.tensor([float('inf'), float('-inf'), float('nan'), 0.0])
output_tensor = torch.neg(input_tensor)
assert output_tensor.shape == input_tensor.shape
assert output_tensor.dtype == input_tensor.dtype
assert torch.all(torch.isclose(output_tensor, torch.tensor([float('-inf'), float('inf'), float('nan'), 0.0])))
