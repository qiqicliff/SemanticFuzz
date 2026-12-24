import torch

input_tensor = torch.tensor([[9.0], [16.0]], dtype=torch.float32)
other_tensor = torch.tensor([2.0, 4.0, 8.0], dtype=torch.float32)
out = torch.empty((2, 3), dtype=torch.float32)
result = torch.div(input_tensor, other_tensor, rounding_mode="floor", out=out)
expected = torch.tensor([[4.0, 2.0, 1.0], [8.0, 4.0, 2.0]])
assert result is out
assert torch.equal(result, expected)
assert result.shape == (2, 3)
assert result.dtype == torch.float32
assert torch.equal(input_tensor, torch.tensor([[9.0], [16.0]]))
assert torch.equal(other_tensor, torch.tensor([2.0, 4.0, 8.0]))
assert result[0, 0].item() == 4.0
assert result[0, 2].item() == 1.0
assert result[1, 1].item() == 4.0
assert result[1, 2].item() == 2.0
assert torch.all(result >= 0)
assert result.min().item() == 1.0
assert result.max().item() == 8.0
assert result.sum().item() == 21.0
assert result.numel() == 6
assert result.device == input_tensor.device
assert result.requires_grad is False
assert torch.allclose(torch.div(input_tensor, other_tensor, rounding_mode="floor"), expected)
assert torch.allclose(result, out)
assert torch.allclose(result * other_tensor, torch.tensor([[8.0, 8.0, 8.0], [16.0, 16.0, 16.0]]))
