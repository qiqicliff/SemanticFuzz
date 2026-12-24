import torch

def test_float32():
    x = torch.tensor([0.0, -1.0, -2.0], dtype=torch.float32)
    y = torch.tensor([0.0, 1.0, 2.0], dtype=torch.float32)
    result = torch.logaddexp(x, y)
    expected = torch.log(torch.exp(x) + torch.exp(y))
    assert torch.allclose(result, expected)
    assert result.dtype == torch.float32
    print("float32 ok")

def test_float64():
    x = torch.tensor([0.5, 1.5], dtype=torch.float64)
    y = torch.tensor([2.5, 0.5], dtype=torch.float64)
    result = torch.logaddexp(x, y)
    expected = torch.log(torch.exp(x) + torch.exp(y))
    assert torch.allclose(result, expected)
    assert result.dtype == torch.float64
    print("float64 ok")

test_float32()
test_float64()
print("dtype tests passed")
