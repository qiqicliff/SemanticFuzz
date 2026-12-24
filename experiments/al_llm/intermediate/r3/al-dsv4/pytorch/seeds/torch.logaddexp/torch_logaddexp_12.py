import torch

x = torch.tensor([1.0, 2.0, 3.0])
y = torch.tensor([2.0, 3.0, 4.0])
result = torch.logaddexp(x, y)
print("Basic logaddexp:", result)

a = torch.tensor([[1.0, 2.0], [3.0, 4.0]])
b = torch.tensor([[4.0, 3.0], [2.0, 1.0]])
res2 = torch.logaddexp(a, b)
print("2D result:", res2)

scalar1 = torch.tensor(0.0)
scalar2 = torch.tensor(0.0)
res3 = torch.logaddexp(scalar1, scalar2)
print("Scalar zero:", res3)

neg1 = torch.tensor(-100.0)
neg2 = torch.tensor(-100.0)
res4 = torch.logaddexp(neg1, neg2)
print("Very negative:", res4)

print("Done")
print("Finished")
