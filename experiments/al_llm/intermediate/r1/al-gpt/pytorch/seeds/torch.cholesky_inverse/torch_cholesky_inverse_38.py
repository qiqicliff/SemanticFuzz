import torch

matrices = torch.tensor([[[4.0, 1.0], [1.0, 3.0]], [[2.0, 0.5], [0.5, 2.0]]], dtype=torch.float64)
factors = torch.linalg.cholesky(matrices)
inverses = torch.cholesky_inverse(factors)
expected = torch.linalg.inv(matrices)
assert inverses.shape == (2, 2, 2)
assert inverses.dtype == torch.float64
assert torch.allclose(inverses, expected)
identity = matrices @ inverses
eyes = torch.eye(2, dtype=matrices.dtype).expand(2, 2, 2)
assert torch.allclose(identity, eyes)
assert torch.allclose(inverses, inverses.transpose(-1, -2))
assert torch.isfinite(inverses).all()
assert torch.all(torch.linalg.det(matrices) > 0)
assert torch.allclose(factors @ factors.transpose(-1, -2), matrices)
assert torch.all(torch.diagonal(inverses, dim1=-2, dim2=-1) > 0)
assert torch.allclose(matrices[0] @ inverses[0], torch.eye(2, dtype=matrices.dtype))
assert torch.allclose(matrices[1] @ inverses[1], torch.eye(2, dtype=matrices.dtype))
print("batched case passed")
