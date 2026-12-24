import torch

def test_inf():
    x = torch.tensor([float("-inf"), 0.0, float("inf")])
    y = torch.tensor([0.0, 0.0, 1.0])
    result = torch.logaddexp(x, y)
    expected = torch.tensor([0.0, torch.log(torch.tensor(2.0)), float("inf")])
    assert torch.allclose(result, expected)
    print("inf ok")

def test_2d():
    x = torch.tensor([[1.0, 2.0], [3.0, 4.0]])
    y = torch.tensor([[4.0, 3.0], [2.0, 1.0]])
    out = torch.empty(2, 2)
    result = torch.logaddexp(x, y, out=out)
    expected = torch.log(torch.exp(x) + torch.exp(y))
    assert torch.allclose(out, expected)
    assert result is out
    print("2d ok")

test_inf()
test_2d()
print("edge tests passed")
