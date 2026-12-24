import torch

input_tensor = torch.tensor([4.0, 6.0, 8.0], dtype=torch.float32)
other_tensor = torch.tensor([2.0, 3.0, 4.0], dtype=torch.float32)
result = torch.div(input_tensor, other_tensor)
assert result.shape == input_tensor.shape
assert result.dtype == torch.float32
assert not torch.isnan(result).any()
assert not torch.isinf(result).any()

result_int = torch.div(torch.tensor([5, 6, 8], dtype=torch.int32), torch.tensor([2, 3, 4], dtype=torch.int32))
assert result_int.dtype == torch.int64
assert result_int.shape == torch.tensor([5, 6, 8], dtype=torch.int32).shape

result_round_floor = torch.div(input_tensor, other_tensor, rounding_mode='floor')
assert result_round_floor.shape == input_tensor.shape
assert result_round_floor.dtype == torch.float32

result_round_trunc = torch.div(input_tensor, other_tensor, rounding_mode='trunc')
assert result_round_trunc.shape == input_tensor.shape
assert result_round_trunc.dtype == torch.float32

out_tensor = torch.empty_like(input_tensor)
torch.div(input_tensor, other_tensor, out=out_tensor)
assert out_tensor.shape == input_tensor.shape
assert out_tensor.dtype == torch.float32