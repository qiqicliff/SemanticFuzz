import torch
z = torch.tensor([1+2j, 3-4j, 5+6j])
out = torch.view_as_real(z)
assert torch.is_complex(z)
assert out.shape == (3, 2)
assert out.dtype == torch.float32
assert out[0, 0] == 1
assert out[0, 1] == 2
out[1, 0] = 10
out[1, 1] = -20
assert z[1] == 10-20j
print(out)
print(z)
