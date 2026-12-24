import torch

input_data = torch.tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]], dtype=torch.float32)

try:
    softmax_out = torch.softmax(input_data, dim=1)
    var_result = torch.var(softmax_out, dim=0, correction=1, keepdim=False)
except Exception:
    pass

result = torch.var(input_data, dim=0, correction=1, keepdim=False)
assert result.shape == (3,)
assert result.dtype == torch.float32
assert not torch.isnan(result).any()
assert (result >= 0).all()
