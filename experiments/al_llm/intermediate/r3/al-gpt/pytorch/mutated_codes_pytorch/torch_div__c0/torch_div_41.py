import torch

input_tensor = torch.tensor([[7, 10, 15]], dtype=torch.int64)
other_tensor = torch.tensor([[2], [5], [3]], dtype=torch.int64)
result = torch.div(input_tensor, other_tensor, rounding_mode="floor")
expected = torch.tensor([[3, 5, 7], [1, 2, 3], [2, 3, 5]])
assert torch.equal(result, expected)
assert result.shape == (3, 3)
assert result.dtype == torch.int64
assert torch.equal(input_tensor, torch.tensor([[7, 10, 15]]))
assert torch.equal(other_tensor, torch.tensor([[2], [5], [3]]))
assert result[0, 0].item() == 3
assert result[0, 2].item() == 7
assert result[1, 1].item() == 2
assert result[2, 2].item() == 5
assert torch.all(result >= 0)
assert result.sum().item() == 31
assert result.min().item() == 1
assert result.max().item() == 7
assert result.numel() == 9
assert torch.equal(torch.div(input_tensor, other_tensor, rounding_mode="trunc"), torch.tensor([[3, 5, 7], [1, 2, 3], [2, 3, 5]]))
assert torch.equal(result, torch.floor_divide(input_tensor, other_tensor))
assert result.device == input_tensor.device
assert result.requires_grad is False
assert torch.equal(result + 1, expected + 1)
assert torch.allclose(result.float(), expected.float())
