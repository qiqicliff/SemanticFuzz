import torch

def test_random_spd():
    torch.manual_seed(0)
    X = torch.randn(3, 3, dtype=torch.float64)
    A = X @ X.T + torch.eye(3, dtype=torch.float64)
    L = torch.linalg.cholesky(A)
    result = torch.cholesky_inverse(L)
    expected = torch.linalg.inv(A)
    assert torch.allclose(result, expected)
    assert result.shape == (3, 3)
    assert torch.allclose(result @ A, torch.eye(3))
    print("Random SPD test passed")
    print("A:")
    print(A)
    print("Inverse:")
    print(result)

if __name__ == "__main__":
    test_random_spd()
    print("done")
