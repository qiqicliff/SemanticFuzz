import torch

prior = torch.tensor([-2.0, -4.0, -6.0])
evidence = torch.tensor([-3.0, -5.0, -7.0])
posterior = torch.logaddexp(prior, evidence)
expected = torch.log(torch.exp(prior) + torch.exp(evidence))
assert torch.allclose(posterior, expected)
assert posterior.shape == prior.shape
assert posterior.dtype == prior.dtype
assert torch.isfinite(posterior).all()
assert torch.all(posterior > prior)
assert torch.all(posterior > evidence)
assert torch.all(posterior < torch.maximum(prior, evidence) + 1.0)
assert torch.all(posterior < 0)
assert torch.all(torch.exp(posterior) < 1)
assert torch.allclose(torch.logaddexp(prior, evidence), torch.logaddexp(evidence, prior))
assert torch.allclose(torch.logaddexp(prior + 2, evidence + 2), posterior + 2)
assert torch.all(posterior[:-1] > posterior[1:])
assert posterior.numel() == 3
assert posterior.device == prior.device
print(posterior)
