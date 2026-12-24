import torch
input_data = torch.tensor([[1, 2, 3], [4, 5, 6]], dtype=torch.int32)
output_buffer = torch.empty((2,), dtype=torch.float64)
result = torch.nanmean(input_data, dim=1, dtype=torch.float64, out=output_buffer)
assert result is output_buffer
assert result.dtype == torch.float64
assert torch.equal(result, torch.tensor([2.0, 5.0], dtype=torch.float64))
keep_result = torch.nanmean(input_data, dim=0, keepdim=True, dtype=torch.float32)
assert keep_result.shape == (1, 3)
assert keep_result.dtype == torch.float32
assert torch.allclose(keep_result, torch.tensor([[2.5, 3.5, 4.5]]))
flat_result = torch.nanmean(input_data, dtype=torch.float64)
assert flat_result.dtype == torch.float64
assert torch.allclose(flat_result, torch.tensor(3.5, dtype=torch.float64))
assert output_buffer.data_ptr() == result.data_ptr()
print(result)
print(keep_result)
print(flat_result)
