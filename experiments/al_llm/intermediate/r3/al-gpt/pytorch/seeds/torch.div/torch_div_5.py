import torch
torch.set_default_dtype(torch.float32)
numerator = torch.tensor([[8], [15], [21]], dtype=torch.int32)
denominator = torch.tensor([2, 3, 7], dtype=torch.int64)
matrix_result = torch.div(numerator, denominator)
assert matrix_result.dtype == torch.float32
assert matrix_result.shape == (3, 3)
expected = torch.tensor([[4.0, 8.0 / 3.0, 8.0 / 7.0], [7.5, 5.0, 15.0 / 7.0], [10.5, 7.0, 3.0]])
assert torch.allclose(matrix_result, expected)
assert torch.isfinite(matrix_result).all()
reverse_result = torch.div(42, numerator)
assert reverse_result.dtype == torch.float32
assert reverse_result.shape == (3, 1)
assert torch.allclose(reverse_result, torch.tensor([[5.25], [2.8], [2.0]]))
scalar_input = torch.tensor(9, dtype=torch.int64)
scalar_denominator = torch.tensor(3, dtype=torch.int32)
scalar_result = torch.div(scalar_input, scalar_denominator)
assert scalar_result.dtype == torch.float32
assert scalar_result.shape == ()
assert scalar_result.item() == 3.0
assert matrix_result.min().item() > 1.0
assert matrix_result.max().item() == 10.5
