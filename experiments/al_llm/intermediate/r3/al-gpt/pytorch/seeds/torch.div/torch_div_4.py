import torch
torch.set_default_dtype(torch.float32)
numerator = torch.tensor([4, 6, 8], dtype=torch.int32)
denominator = torch.tensor([2, 3, 4], dtype=torch.int64)
result = torch.div(numerator, denominator)
assert result.dtype == torch.float32
assert result.shape == (3,)
assert torch.allclose(result, torch.tensor([2.0, 2.0, 2.0]))
scalar_result = torch.div(numerator, 2)
assert scalar_result.dtype == torch.float32
assert torch.allclose(scalar_result, torch.tensor([2.0, 3.0, 4.0]))
negative_result = torch.div(torch.tensor([-5, -7], dtype=torch.int64), torch.tensor([2, 2]))
assert negative_result.dtype == torch.float32
assert torch.allclose(negative_result, torch.tensor([-2.5, -3.5]))
float_result = torch.div(torch.tensor([1.0, 2.0]), torch.tensor([4.0, 4.0]))
assert float_result.dtype == torch.float32
assert torch.allclose(float_result, torch.tensor([0.25, 0.5]))
assert torch.isfinite(result).all()
assert (result > 0).all()
assert torch.equal(result, result.clone())
