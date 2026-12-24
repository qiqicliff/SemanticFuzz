import torch

input_tensor = torch.tensor([[5.0], [-7.0]], dtype=torch.float64)
other_tensor = torch.tensor([2.0, -2.0, 4.0], dtype=torch.float64)
result = torch.div(input_tensor, other_tensor, rounding_mode="trunc")
expected = torch.tensor([[2.0, -2.0, 1.0], [-3.0, 3.0, -1.0]], dtype=torch.float64)
assert torch.equal(result, expected)
assert result.shape == (2, 3)
assert result.dtype == torch.float64
assert torch.equal(input_tensor, torch.tensor([[5.0], [-7.0]], dtype=torch.float64))
assert torch.equal(other_tensor, torch.tensor([2.0, -2.0, 4.0], dtype=torch.float64))
assert result[0, 0].item() == 2.0
assert result[0, 1].item() == -2.0
assert result[1, 0].item() == -3.0
assert result[1, 1].item() == 3.0
assert result[1, 2].item() == -1.0
assert result.numel() == 6
assert result.min().item() == -3.0
assert result.max().item() == 3.0
assert torch.all(torch.isfinite(result))
assert result.device == input_tensor.device
assert result.requires_grad is False
assert torch.equal(torch.div(input_tensor, other_tensor, rounding_mode="trunc"), expected)
assert torch.allclose(result.abs(), expected.abs())
assert torch.allclose(result + result, expected * 2)
assert torch.allclose(result.sum(), torch.tensor(0.0, dtype=torch.float64))
