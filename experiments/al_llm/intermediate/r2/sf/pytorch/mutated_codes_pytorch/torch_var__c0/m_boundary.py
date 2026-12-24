import torch

input_data = torch.tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
result = torch.var(input_data, dim=0, correction=0, keepdim=False)
assert result.shape == (3,)
assert result.dtype == torch.float32
assert not torch.isnan(result).any()
assert (result >= 0).all()

result_keepdim = torch.var(input_data, dim=0, correction=0, keepdim=True)
assert result_keepdim.shape == (1, 3)

result_all_dim = torch.var(input_data, correction=0)
assert result_all_dim.shape == ()

result_no_dim = torch.var(input_data, dim=None, correction=0)
assert result_no_dim.shape == ()

result_out = torch.empty(3)
torch.var(input_data, dim=0, correction=0, keepdim=False, out=result_out)
assert result_out.shape == (3,)
assert result_out.dtype == torch.float32

try:
    torch.var(input_data, dim=0, correction=-1)
    assert False, "Expected ValueError for negative correction"
except ValueError:
    pass

try:
    torch.var(input_data, dim=5)
    assert False, "Expected IndexError for out-of-bounds dim"
except IndexError:
    pass

# Edge case: inf, nan, extreme integers
input_inf = torch.tensor([[float('inf'), 2.0, 3.0], [4.0, 5.0, 6.0]])
result_inf = torch.var(input_inf, dim=0, correction=0, keepdim=False)
assert result_inf.shape == (3,)
assert result_inf.dtype == torch.float32

input_nan = torch.tensor([[float('nan'), 2.0, 3.0], [4.0, 5.0, 6.0]])
result_nan = torch.var(input_nan, dim=0, correction=0, keepdim=False)
assert result_nan.shape == (3,)
assert result_nan.dtype == torch.float32

input_large_int = torch.tensor([[2**63 - 1, 2**63 - 2, 2**63 - 3], [2**63 - 4, 2**63 - 5, 2**63 - 6]], dtype=torch.float64)
result_large_int = torch.var(input_large_int, dim=0, correction=0, keepdim=False)
assert result_large_int.shape == (3,)
assert result_large_int.dtype == torch.float64

input_small_int = torch.tensor([[-2**31, -2**31 + 1, -2**31 + 2], [-2**31 + 3, -2**31 + 4, -2**31 + 5]], dtype=torch.float64)
result_small_int = torch.var(input_small_int, dim=0, correction=0, keepdim=False)
assert result_small_int.shape == (3,)
assert result_small_int.dtype == torch.float64

input_zero = torch.tensor([[0.0, 0.0, 0.0], [0.0, 0.0, 0.0]])
result_zero = torch.var(input_zero, dim=0, correction=0, keepdim=False)
assert result_zero.shape == (3,)
assert result_zero.dtype == torch.float32
assert (result_zero == 0.0).all()

input_one = torch.tensor([[1.0, 1.0, 1.0], [1.0, 1.0, 1.0]])
result_one = torch.var(input_one, dim=0, correction=0, keepdim=False)
assert result_one.shape == (3,)
assert result_one.dtype == torch.float32
assert (result_one == 0.0).all()

input_neg_one = torch.tensor([[-1.0, -1.0, -1.0], [-1.0, -1.0, -1.0]])
result_neg_one = torch.var(input_neg_one, dim=0, correction=0, keepdim=False)
assert result_neg_one.shape == (3,)
assert result_neg_one.dtype == torch.float32
assert (result_neg_one == 0.0).all()
