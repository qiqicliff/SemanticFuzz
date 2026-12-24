import torch
input_tensor = torch.tensor([[8.0], [15.0], [21.0]], dtype=torch.float32)
other_tensor = torch.tensor([2.0, 3.0, 7.0], dtype=torch.float32)
result = torch.div(input_tensor, other_tensor)
expected = torch.tensor([[4.0, 8.0 / 3.0, 8.0 / 7.0], [7.5, 5.0, 15.0 / 7.0], [10.5, 7.0, 3.0]])
torch.testing.assert_close(result, expected)
assert result.shape == (3, 3)
assert result.dtype == torch.float32
assert torch.allclose(result[0], torch.tensor([4.0, 8.0 / 3.0, 8.0 / 7.0]))
assert torch.allclose(result[:, 1], torch.tensor([8.0 / 3.0, 5.0, 7.0]))
assert result[1, 0].item() == 7.5
assert result[2, 2].item() == 3.0
assert torch.isfinite(result).all()
row = torch.tensor([12.0, 18.0, 24.0])
column = torch.tensor([[3.0], [6.0]])
broadcast_result = torch.div(row, column)
broadcast_expected = torch.tensor([[4.0, 6.0, 8.0], [2.0, 3.0, 4.0]])
torch.testing.assert_close(broadcast_result, broadcast_expected)
assert broadcast_result.shape == (2, 3)
assert broadcast_result[1, 1].item() == 3.0
assert (broadcast_result > 0).all()
