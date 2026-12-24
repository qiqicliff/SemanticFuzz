import torch
matrix = torch.tensor([[0.0, 0.5], [2.0, 4.0]])
output = torch.special.i0e(matrix)
assert output.shape == matrix.shape
assert output.dtype == matrix.dtype
assert torch.isfinite(output).all()
assert torch.all(output > 0)
assert torch.isclose(output[0, 0], torch.tensor(1.0))
expected = torch.special.i0e(torch.tensor(0.5))
assert torch.isclose(output[0, 1], expected)
print(output)
print("matrix test passed")
