import torch

input_tensor = torch.tensor([[[12.0], [18.0], [24.0]], [[30.0], [36.0], [42.0]]])
other_tensor = torch.tensor([2.0, 3.0, 6.0])
result = torch.div(input_tensor, other_tensor)
expected = torch.tensor([[[6.0, 4.0, 2.0], [9.0, 6.0, 3.0], [12.0, 8.0, 4.0]], [[15.0, 10.0, 5.0], [18.0, 12.0, 6.0], [21.0, 14.0, 7.0]]])
assert result.shape == (2, 3, 3)
assert torch.allclose(result, expected)
assert result.dtype == torch.float32
assert torch.isfinite(result).all()
assert torch.all(result >= 2.0)
assert torch.div(torch.tensor([[5.0], [11.0]]), torch.tensor([2.0, 3.0])).shape == (2, 2)
assert torch.div(torch.tensor([[5.0], [11.0]]), torch.tensor([2.0, 3.0])).tolist() == [[2.5, 1.6666666269302368], [5.5, 3.6666667461395264]]
assert torch.div(torch.tensor([5.0, 11.0]), torch.tensor([[2.0], [3.0]])).shape == (2, 2)
assert torch.div(torch.tensor([5.0, 11.0]), torch.tensor([[2.0], [3.0]])).tolist() == [[2.5, 5.5], [1.6666666269302368, 3.6666667461395264]]
truncated = torch.div(torch.tensor([7.0, -7.0]), 3, rounding_mode="trunc")
floored = torch.div(torch.tensor([7.0, -7.0]), 3, rounding_mode="floor")
assert truncated.tolist() == [2.0, -2.0]
assert floored.tolist() == [2.0, -3.0]
out = torch.empty_like(result)
assert torch.div(input_tensor, other_tensor, out=out) is out
assert torch.allclose(out, expected)
assert torch.div(torch.tensor([4, 9]), torch.tensor([2, 3])).tolist() == [2, 3]
assert torch.div(torch.tensor([4, 9]), torch.tensor([2, 3]), rounding_mode="floor").tolist() == [2, 3]
assert torch.div(torch.tensor([0.0, 10.0]), torch.tensor([2.0, 5.0])).tolist() == [0.0, 2.0]
assert result[1, 2, 2].item() == 7.0
