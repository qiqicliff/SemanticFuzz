import torch
torch.set_default_dtype(torch.float64)
numerator = torch.tensor([7, 18, 25], dtype=torch.int32)
denominator = torch.tensor([2, 4, 10], dtype=torch.int64)
result = torch.div(numerator, denominator)
assert result.dtype == torch.float64
assert result.shape == (3,)
assert torch.allclose(result, torch.tensor([3.5, 4.5, 2.5]))
scalar_result = torch.div(torch.tensor([3, 8, 15], dtype=torch.int16), 2)
assert scalar_result.dtype == torch.float64
assert torch.allclose(scalar_result, torch.tensor([1.5, 4.0, 7.5]))
mixed_result = torch.div(torch.tensor([5, 9], dtype=torch.int64), torch.tensor([2.0, 3.0], dtype=torch.float32))
assert mixed_result.dtype == torch.float64
assert torch.allclose(mixed_result, torch.tensor([2.5, 3.0]))
broadcast_result = torch.div(torch.tensor([[6], [12]], dtype=torch.int32), torch.tensor([2, 3, 4], dtype=torch.int64))
assert broadcast_result.dtype == torch.float64
assert broadcast_result.shape == (2, 3)
assert torch.allclose(broadcast_result, torch.tensor([[3.0, 2.0, 1.5], [6.0, 4.0, 3.0]]))
assert torch.isfinite(broadcast_result).all()
assert result.sum().item() == 10.5
