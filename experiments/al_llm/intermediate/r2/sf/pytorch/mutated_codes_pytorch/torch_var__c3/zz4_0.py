import torch
input_data = torch.tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
result = torch.var(input_data, dim=0, correction=9223372036854775807,
    keepdim=False)
assert result.shape == (3,)
assert result.dtype == torch.float32
assert result.numel() > 0
result_keepdim = torch.var(input_data, dim=0, correction=1, keepdim=True)
assert result_keepdim.shape == (1, 3)
result_no_dim = torch.var(input_data, correction=1)
assert result_no_dim.shape == ()
assert result_no_dim.dtype == torch.float32
out_tensor = torch.empty(3)
torch.var(input_data, dim=0, correction=1, keepdim=False, out=out_tensor)
assert out_tensor.shape == (3,)
assert torch.equal(out_tensor, result)
