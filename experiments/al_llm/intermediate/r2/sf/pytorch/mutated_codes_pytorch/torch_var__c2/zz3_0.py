import torch
input_data = torch.tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
result1 = torch.var(input_data, correction=9223372036854775807, keepdim=False)
assert result1.dim() == 0
result2 = torch.var(input_data, dim=0, correction=1, keepdim=False)
assert result2.shape == torch.Size([3])
result3 = torch.var(input_data, dim=0, correction=1, keepdim=True)
assert result3.shape == torch.Size([1, 3])
result4 = torch.var(input_data, dim=1, correction=0, keepdim=True)
assert result4.shape == torch.Size([2, 1])
out_tensor = torch.empty(3)
torch.var(input_data, dim=0, correction=1, keepdim=False, out=out_tensor)
assert out_tensor.shape == torch.Size([3])
input_high_dim = torch.randn(2, 3, 4, 5)
result5 = torch.var(input_high_dim, dim=(1, 2), correction=1, keepdim=True)
assert result5.shape == torch.Size([2, 1, 1, 5])
try:
    torch.var(torch.tensor([[1, 2], [3, 4]], dtype=torch.int32), dim=0)
    assert False, 'Expected RuntimeError for non-floating input'
except RuntimeError:
    pass
try:
    torch.var(input_data, dim=5, correction=1)
    assert False, 'Expected IndexError for out-of-bounds dim'
except IndexError:
    pass
result6 = torch.var(input_data, dim=0, correction=-1, keepdim=False)
assert result6.shape == torch.Size([3])
