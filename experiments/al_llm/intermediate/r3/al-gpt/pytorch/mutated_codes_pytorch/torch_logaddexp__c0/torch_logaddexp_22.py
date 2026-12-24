import torch
left = torch.tensor([[1.0], [3.0]])
right = torch.tensor([[2.0, 4.0, 6.0]])
value = torch.logaddexp(left, right)
assert value.shape == (2, 3)
assert torch.allclose(value, torch.log(torch.exp(left) + torch.exp(right)))
assert torch.all(value >= left)
assert torch.all(value >= right)
assert torch.isfinite(value).all()
assert torch.logaddexp(left, right).dtype == left.dtype
assert torch.logaddexp(left, right).device == left.device
assert torch.allclose(value, torch.logaddexp(right, left))
assert torch.allclose(value[0], torch.logaddexp(left[0], right[0]))
assert torch.allclose(value[:, 0], torch.logaddexp(left[:, 0], right[:, 0]))
assert value[0, 0].item() > 2.0
assert value[1, 2].item() > 6.0
assert value.numel() == 6
assert not torch.equal(value, torch.logsumexp(torch.stack([left.expand_as(value), right.expand_as(value)]), dim=0))
assert torch.all(value > torch.maximum(left, right))
assert torch.logaddexp(torch.tensor([0.0]), torch.tensor([0.0])).item() > 0
assert torch.logaddexp(torch.tensor([-4.0]), torch.tensor([-4.0])).item() > -4.0
assert torch.logaddexp(torch.tensor([8.0]), torch.tensor([-8.0])).item() > 8.0
assert torch.allclose(torch.logaddexp(left, right), value)
assert value.ndim == 2
