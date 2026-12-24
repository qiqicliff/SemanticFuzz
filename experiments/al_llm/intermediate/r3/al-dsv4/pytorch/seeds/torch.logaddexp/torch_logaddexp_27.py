import torch

def test_basic():
    x = torch.tensor([1.0, 2.0, 3.0])
    y = torch.tensor([2.0, 3.0, 4.0])
    result = torch.logaddexp(x, y)
    expected = torch.log(torch.exp(x) + torch.exp(y))
    assert torch.allclose(result, expected)
    print("basic ok")

def test_broadcast():
    x = torch.tensor([[1.0], [2.0]])
    y = torch.tensor([1.0, 2.0, 3.0])
    result = torch.logaddexp(x, y)
    expected = torch.log(torch.exp(x) + torch.exp(y))
    assert result.shape == (2, 3)
    assert torch.allclose(result, expected)
    print("broadcast ok")

test_basic()
test_broadcast()
print("done")
print("all tests passed")
