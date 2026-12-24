import torch

input_data = torch.tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]], requires_grad=True)
optimizer = torch.optim.Adam([input_data], lr=0.01)

try:
    loss = torch.var(input_data, dim=0, correction=1, keepdim=False).sum()
    loss.backward()
    optimizer.step()
except Exception:
    pass

result = torch.var(input_data, dim=0, correction=1, keepdim=False)
assert result.shape == (3,)
assert result.dtype == torch.float32
assert not torch.isnan(result).any()
assert (result >= 0).all()
