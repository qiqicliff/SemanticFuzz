import torch
matrix = torch.tensor([[True, False, False], [False, True, True]], dtype=torch.bool)
original = matrix.clone()
expected = torch.tensor([[False, True], [True, False], [True, False]], dtype=torch.bool)
transposed = matrix.t()
result = torch.bitwise_not(transposed)
assert torch.equal(result, expected)
assert result.shape == (3, 2)
assert result.dtype == torch.bool
out = torch.empty_like(transposed)
returned = torch.bitwise_not(transposed, out=out)
assert torch.equal(out, expected)
assert returned.data_ptr() == out.data_ptr()
assert torch.equal(matrix, original)
assert torch.equal(transposed, matrix.t())
assert torch.count_nonzero(result).item() == 3
assert result.numel() == 6
