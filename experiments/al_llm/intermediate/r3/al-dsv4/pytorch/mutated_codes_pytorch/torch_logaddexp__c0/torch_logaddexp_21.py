import torch

log_p = torch.tensor([-float('inf'), -1.0, -0.5])
log_q = torch.tensor([-2.0, -float('inf'), -0.5])
result = torch.logaddexp(log_p, log_q)
print(result)
expected = torch.log(torch.exp(log_p) + torch.exp(log_q))
print(torch.allclose(result, expected, equal_nan=True))

log_a = torch.tensor([-1000.0, -1000.0])
log_b = torch.tensor([-1000.0, -1000.0])
sum_log = torch.logaddexp(log_a, log_b)
print(sum_log)
print(sum_log.dtype)

x1 = torch.randn(4, dtype=torch.float64)
y1 = torch.randn(4, dtype=torch.float64)
r1 = torch.logaddexp(x1, y1)
r2 = torch.log(torch.exp(x1) + torch.exp(y1))
print(torch.max(torch.abs(r1 - r2)))

assert r1.shape == (4,)
print("all good")
