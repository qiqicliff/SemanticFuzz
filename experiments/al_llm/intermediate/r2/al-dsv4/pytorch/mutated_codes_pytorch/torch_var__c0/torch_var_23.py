import torch

a = torch.tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
b = torch.tensor([[0.5, 1.5, 2.5], [3.5, 4.5, 5.5]])

for dim in (0, 1):
    for keepdim in (False, True):
        res = torch.var(a, dim=dim, correction=1, keepdim=keepdim)
        print("a dim", dim, "keepdim", keepdim, "shape", res.shape)
        print(res)

res0 = torch.var(b, dim=0, correction=0, keepdim=False)
print("b correction=0 dim=0:")
print(res0)

out = torch.empty(3)
torch.var(b, dim=0, correction=1, keepdim=False, out=out)
print("out:", out)
