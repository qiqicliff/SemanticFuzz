import torch

input_tensor = torch.tensor([[8.0], [12.0]], dtype=torch.float32)
other_tensor = torch.tensor([2.0, 4.0, 8.0], dtype=torch.float32)
result = torch.div(input_tensor, other_tensor)
expected = torch.tensor([[4.0, 2.0, 1.0], [6.0, 3.0, 1.5]])
assert torch.allclose(result, expected)
assert result.shape == (2, 3)
assert result.dtype == torch.float32
assert torch.isfinite(result).all()
assert torch.equal(input_tensor, torch.tensor([[8.0], [12.0]]))
assert torch.equal(other_tensor, torch.tensor([2.0, 4.0, 8.0]))
assert result[0, 0].item() == 4.0
assert result[1, 1].item() == 3.0
assert result[0, 2].item() == 1.0
assert result[1, 2].item() == 1.5
assert result.numel() == 6
assert result.min().item() == 1.0
assert result.max().item() == 6.0
assert torch.all(result > 0)
assert torch.allclose(result.sum(), torch.tensor(17.5))
assert torch.allclose(result.mean(), torch.tensor(17.5 / 6))
assert result.device == input_tensor.device
assert result.requires_grad is False
assert torch.allclose(torch.div(result, 2), expected / 2)
assert torch.allclose(result * other_tensor, input_tensor.expand_as(result))
