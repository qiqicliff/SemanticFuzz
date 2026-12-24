import torch

def test_cholesky_inverse_upper():
    L = torch.tensor([[2.0, 1.0], [0.0, 3.0]], dtype=torch.float64)
    A = L.T @ L
    result = torch.cholesky_inverse(L, upper=True)
    expected = torch.linalg.inv(A)
    assert torch.allclose(result, expected)
    assert result.shape == (2, 2)
    assert result.dtype == torch.float64
    assert torch.allclose(result, result.T)
    assert torch.allclose(result @ A, torch.eye(2))
    print("Upper factor passed")
    print("L upper:")
    print(L)
    print("Inverse:")
    print(result)

if __name__ == "__main__":
    test_cholesky_inverse_upper()
    print("done")
