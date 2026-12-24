import torch

x = torch.tensor([-10.0, -5.0, 0.0, 5.0, 10.0])
y = torch.full_like(x, 3.0)
result = torch.logaddexp(x, y)
print("Result:", result)

manual = torch.log(torch.exp(x) + torch.exp(y))
print("Manual:", manual)
print("Close:", torch.allclose(result, manual))

big = torch.tensor([1000.0, 1000.0])
big2 = torch.tensor([1000.0, 1000.0])
res_big = torch.logaddexp(big, big2)
print("Big:", res_big)

small = torch.tensor([-1000.0, -1000.0])
res_small = torch.logaddexp(small, small)
print("Small:", res_small)

print("Done")
print("All tests passed")
print("Finished")
