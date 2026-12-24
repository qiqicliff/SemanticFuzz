import torch

input_data = torch.tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]], requires_grad=True)

try:
    var_result = torch.var(input_data, dim=0, correction=1, keepdim=False)
    grads = torch.autograd.grad(var_result.sum(), input_data, create_graph=True)
except Exception:
    pass

result = torch.var(input_data, dim=0, correction=1, keepdim=False)
assert result.shape == (3,)
assert result.dtype == torch.float32
assert not torch.isnan(result).any()
assert (result >= 0).all()
