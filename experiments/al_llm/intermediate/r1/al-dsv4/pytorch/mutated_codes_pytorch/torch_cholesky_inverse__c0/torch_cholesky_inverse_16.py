import torch

def test_cholesky_inverse_lower():
    L = torch.tensor([[3.0, 0.0], [2.0, 1.0]], dtype=torch.float32)
    A = L @ L.T
    result = torch.cholesky_inverse(L)
    expected = torch.linalg.inv(A)
    assert torch.allclose(result, expected)
    assert result.shape == (2, 2)
    assert result.dtype == torch.float32
    assert torch.allclose(result, result.T)
    assert torch.allclose(result @ A, torch.eye(2))
    print("Cholesky inverse lower factor test passed")
    print("Input L:")
    print(L)
    print("Inverse:")
    print(result)

if __name__ == "__main__":
    test_cholesky_inverse_lower()
    print("done")
