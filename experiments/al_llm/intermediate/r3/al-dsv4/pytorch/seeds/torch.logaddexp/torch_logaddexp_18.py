import torch

def show(x, y):
    r = torch.logaddexp(x, y)
    print(r)
    return r

x1 = torch.tensor([float('inf'), float('-inf'), float('nan')])
y1 = torch.tensor([0.0, 0.0, 0.0])
r1 = show(x1, y1)

x2 = torch.tensor([-1000.0, 1000.0])
y2 = torch.tensor([-1000.0, 1000.0])
r2 = torch.logaddexp(x2, y2)
expected = torch.tensor([-999.3068528194407, 1000.6931471805599])
assert torch.allclose(r2, expected, equal_nan=True)
print(r2)
x3 = torch.tensor([-float('inf'), float('inf')])
y3 = torch.tensor([float('inf'), -float('inf')])
r3 = torch.logaddexp(x3, y3)
print(r3)
assert torch.isinf(r3[0]) and r3[0]
