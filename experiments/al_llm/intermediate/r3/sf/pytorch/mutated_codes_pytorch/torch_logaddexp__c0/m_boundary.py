import torch

x = torch.tensor([1.0, 2.0, 3.0])
y = torch.tensor([2.0, 3.0, 4.0])
result = torch.logaddexp(x, y)
assert result.shape == x.shape
assert result.dtype == x.dtype
assert not torch.isnan(result).any()
assert not torch.isinf(result).any()

out_tensor = torch.empty_like(x)
torch.logaddexp(x, y, out=out_tensor)
assert torch.equal(result, out_tensor)

x_inf = torch.tensor([float('inf'), 1.0, -float('inf')])
y_inf = torch.tensor([1.0, float('inf'), float('inf')])
result_inf = torch.logaddexp(x_inf, y_inf)
assert torch.isinf(result_inf).sum() == 1
assert result_inf[0] == float('inf')
assert result_inf[1] == float('inf')
assert not torch.isnan(result_inf[2])

# BOUNDARY VALUE MUTATION: insert edge-case values
x_boundary = torch.tensor([float('inf'), float('-inf'), float('nan'), 0, -1, 1, 2**63-1, -2**31])
y_boundary = torch.tensor([float('-inf'), float('inf'), float('nan'), 1, -1, 0, -2**31, 2**63-1])
result_boundary = torch.logaddexp(x_boundary, y_boundary)
