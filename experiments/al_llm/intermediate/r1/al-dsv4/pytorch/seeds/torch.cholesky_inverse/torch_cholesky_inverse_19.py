import torch

def test_cholesky_inverse_out():
    L = torch.tensor([[1.0, 0.0], [0.5, 2.0]], dtype=torch.float32)
    A = L @ L.T
    out = torch.empty(2, 2, dtype=torch.float32)
    result = torch.cholesky_inverse(L, upper=False, out=out)
    expected = torch.linalg.inv(A)
    assert result is out
    assert out.dtype == torch.float32
    assert torch.allclose(out, expected)
    assert torch.allclose(out @ A, torch.eye(2))
    print("out parameter test passed")
    print("L:")
    print(L)
    print("Inverse:")
    print(out)

if __name__ == "__main__":
    test_cholesky_inverse_out()
    print("done")
