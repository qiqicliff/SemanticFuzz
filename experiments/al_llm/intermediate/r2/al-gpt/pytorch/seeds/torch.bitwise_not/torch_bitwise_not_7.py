import torch
input_tensor = torch.tensor([[False, True], [True, False]], dtype=torch.bool)
expected = torch.tensor([[True, False], [False, True]], dtype=torch.bool)
result = torch.bitwise_not(input_tensor)
assert torch.equal(result, expected)
assert result.dtype == torch.bool
assert result.shape == (2, 2)
assert torch.equal(input_tensor, torch.tensor([[False, True], [True, False]], dtype=torch.bool))
out = torch.empty((2, 2), dtype=torch.bool)
torch.bitwise_not(input_tensor, out=out)
assert torch.equal(out, expected)
single = torch.tensor([False], dtype=torch.bool)
single_result = torch.bitwise_not(single)
assert single_result.tolist() == [True]
assert torch.equal(torch.bitwise_not(single_result), single)
assert result.contiguous()
assert result.numel() == 4
