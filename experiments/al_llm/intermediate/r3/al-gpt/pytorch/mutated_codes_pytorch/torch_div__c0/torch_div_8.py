import torch

input_tensor = torch.tensor([[12.0, 18.0, 24.0], [30.0, 36.0, 42.0]], dtype=torch.float32)
other_tensor = torch.tensor([2.0, 3.0, 6.0], dtype=torch.float32)
result = torch.div(input_tensor, other_tensor)
expected = torch.tensor([[6.0, 6.0, 4.0], [15.0, 12.0, 7.0]])
assert torch.allclose(result, expected)
assert result.shape == (2, 3)
assert result.dtype == torch.float32
assert torch.isfinite(result).all()
assert torch.equal(result[0], torch.tensor([6.0, 6.0, 4.0]))
assert torch.equal(result[:, 0], torch.tensor([6.0, 15.0]))
assert torch.div(torch.tensor([9.0, 10.0]), 2).tolist() == [4.5, 5.0]
assert torch.div(torch.tensor([9.0, 10.0]), 2, rounding_mode="trunc").tolist() == [4.0, 5.0]
assert torch.div(torch.tensor([9.0, 10.0]), 2, rounding_mode="floor").tolist() == [4.0, 5.0]
assert torch.div(torch.tensor([-9.0, -10.0]), 2, rounding_mode="trunc").tolist() == [-4.0, -5.0]
assert torch.div(torch.tensor([-9.0, -10.0]), 2, rounding_mode="floor").tolist() == [-5.0, -5.0]
out = torch.empty_like(input_tensor)
returned = torch.div(input_tensor, other_tensor, out=out)
assert returned is out
assert torch.allclose(out, expected)
assert torch.div(torch.tensor([[8.0], [15.0]]), torch.tensor([2.0, 3.0])).shape == (2, 2)
assert torch.div(torch.tensor([8.0, 15.0]), torch.tensor([[2.0], [3.0]])).shape == (2, 2)
assert torch.div(torch.tensor([1.0, 2.0]), torch.tensor([1.0, 2.0])).tolist() == [1.0, 1.0]
assert torch.div(torch.tensor([7.0]), torch.tensor([2.0])).item() == 3.5
assert result[1, 2].item() == 7.0
