import torch

input_data = torch.tensor([[[1.0, 2.0, 3.0]], [[4.0, 5.0, 6.0]]])
result = torch.var(input_data, dim=1, correction=1, keepdim=False)
assert result.shape == (2,)
assert result.dtype == torch.float32
assert not torch.isnan(result).any()
assert (result >= 0).all()

result_keepdim = torch.var(input_data, dim=1, correction=1, keepdim=True)
assert result_keepdim.shape == (2, 1)

result_all_dim = torch.var(input_data, correction=1)
assert result_all_dim.shape == ()

result_no_dim = torch.var(input_data, dim=None, correction=1)
assert result_no_dim.shape == ()

result_out = torch.empty(2)
torch.var(input_data, dim=1, correction=1, keepdim=False, out=result_out)
assert result_out.shape == (2,)
assert result_out.dtype == torch.float32

try:
    torch.var(input_data, dim=3)
    assert False, "Expected IndexError for out-of-bounds dim"
except IndexError:
    pass

try:
    torch.var(input_data, correction=-1)
    assert False, "Expected ValueError for negative correction"
except ValueError:
    pass
