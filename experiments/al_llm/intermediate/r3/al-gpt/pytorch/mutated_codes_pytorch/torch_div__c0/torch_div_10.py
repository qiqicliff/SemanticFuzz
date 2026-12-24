import torch

input_tensor = torch.tensor([[9.0], [16.0], [25.0]], dtype=torch.float64)
other_tensor = torch.tensor([[3.0, 2.0, 1.0, 0.5]], dtype=torch.float64)
result = torch.div(input_tensor, other_tensor)
expected = torch.tensor([[3.0, 4.5, 9.0, 18.0], [5.333333333333333, 8.0, 16.0, 32.0], [8.333333333333334, 12.5, 25.0, 50.0]], dtype=torch.float64)
assert result.shape == (3, 4)
assert torch.allclose(result, expected)
assert result.dtype == torch.float64
assert torch.isfinite(result).all()
assert torch.all(result > 0)
assert torch.div(torch.tensor([[10.0], [20.0]], dtype=torch.float64), torch.tensor([2.0, 4.0, 5.0], dtype=torch.float64)).shape == (2, 3)
assert torch.allclose(torch.div(torch.tensor([[10.0], [20.0]]), torch.tensor([2.0, 4.0, 5.0])), torch.tensor([[5.0, 2.5, 2.0], [10.0, 5.0, 4.0]]))
assert torch.div(torch.tensor([[-5.0], [5.0]]), torch.tensor([2.0, -2.0])).shape == (2, 2)
assert torch.div(torch.tensor([-5.0, 5.0]), 2, rounding_mode="trunc").tolist() == [-2.0, 2.0]
assert torch.div(torch.tensor([-5.0, 5.0]), 2, rounding_mode="floor").tolist() == [-3.0, 2.0]
out = torch.empty_like(result)
returned = torch.div(input_tensor, other_tensor, out=out)
assert returned is out
assert torch.allclose(out, expected)
assert torch.div(torch.tensor([12.0]), torch.tensor([3.0])).item() == 4.0
assert torch.div(torch.tensor([[6.0, 8.0]]), 2).tolist() == [[3.0, 4.0]]
assert torch.div(torch.tensor([6, 8]), torch.tensor([2, 4])).tolist() == [3, 2]
assert torch.div(torch.tensor([6, 8]), torch.tensor([2, 4]), rounding_mode="trunc").tolist() == [3, 2]
assert result[2, 3].item() == 50.0
assert torch.allclose(result[:, 0], torch.tensor([3.0, 5.333333333333333, 8.333333333333334], dtype=torch.float64))
