import torch

input_tensor = torch.tensor([[[8.0, 12.0, 16.0]]], dtype=torch.float32)
other_tensor = torch.tensor([[[2.0], [3.0]], [[4.0], [6.0]]], dtype=torch.float32)
result = torch.div(input_tensor, other_tensor)
expected = torch.tensor([[[[4.0, 6.0, 8.0], [2.6666667, 4.0, 5.3333335]], [[2.0, 3.0, 4.0], [1.3333334, 2.0, 2.6666667]]]])
assert result.shape == (2, 2, 1, 3)
assert torch.allclose(result, expected, atol=1e-5)
assert result.dtype == torch.float32
assert torch.isfinite(result).all()
assert torch.div(torch.tensor([8.0, 12.0]), torch.tensor([[2.0], [3.0]])).shape == (2, 2)
assert torch.allclose(torch.div(torch.tensor([8.0, 12.0]), torch.tensor([[2.0], [3.0]])), torch.tensor([[4.0, 6.0], [2.6666667, 4.0]]))
assert torch.div(torch.tensor([[8.0], [12.0]]), torch.tensor([2.0, 4.0])).tolist() == [[4.0, 2.0], [6.0, 3.0]]
assert torch.div(torch.tensor([-8.0, 8.0]), 3, rounding_mode="trunc").tolist() == [-2.0, 2.0]
assert torch.div(torch.tensor([-8.0, 8.0]), 3, rounding_mode="floor").tolist() == [-3.0, 2.0]
out = torch.empty_like(result)
assert torch.div(input_tensor, other_tensor, out=out) is out
assert torch.allclose(out, expected, atol=1e-5)
assert torch.div(torch.tensor([0.0, 9.0]), torch.tensor([3.0, 3.0])).tolist() == [0.0, 3.0]
assert torch.div(torch.tensor([5, 10]), torch.tensor([2, 4])).tolist() == [2, 2]
assert torch.div(torch.tensor([5, 10]), torch.tensor([2, 4]), rounding_mode="floor").tolist() == [2, 2]
assert torch.div(torch.tensor([[6.0], [12.0]]), torch.tensor([[2.0, 3.0]])).shape == (2, 2)
assert torch.allclose(torch.div(torch.tensor([[6.0], [12.0]]), torch.tensor([[2.0, 3.0]])), torch.tensor([[3.0, 2.0], [6.0, 4.0]]))
assert result[0, 0, 0, 2].item() == 8.0
