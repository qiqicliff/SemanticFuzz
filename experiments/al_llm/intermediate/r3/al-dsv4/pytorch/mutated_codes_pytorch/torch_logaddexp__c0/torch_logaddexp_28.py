import torch

def test_out():
    x = torch.tensor([100.0, 200.0, 300.0])
    y = torch.tensor([100.0, 200.0, 300.0])
    out = torch.empty(3)
    result = torch.logaddexp(x, y, out=out)
    assert result is out
    expected = x + torch.log(torch.tensor(2.0))
    assert torch.allclose(out, expected)
    print("out ok")

def test_large_values():
    a = torch.tensor([1000.0, -1000.0])
    b = torch.tensor([1000.0, -1000.0])
    r = torch.logaddexp(a, b)
    assert torch.allclose(r, torch.tensor([1000.0 + torch.log(torch.tensor(2.0)), -1000.0 + torch.log(torch.tensor(2.0))]))
    print("large ok")

test_out()
test_large_values()
print("out and large tests passed")
print("done")
