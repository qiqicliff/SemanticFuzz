import torch

def main():
    x = torch.tensor([1000.0, 1001.0, 1002.0])
    y = torch.tensor([1000.0, 1001.0, 1002.0])
    result = torch.logaddexp(x, y)
    print(result)
    max_val = torch.max(torch.stack([x, y]), dim=0).values
    expected = max_val + torch.log(torch.exp(x - max_val) + torch.exp(y - max_val))
    print(torch.allclose(result, expected))
    a = torch.randn(4)
    b = torch.randn(4)
    res = torch.logaddexp(a, b)
    print(res)
    print(res.shape)
    x2 = torch.tensor([0.0, 1.0, 2.0])
    y2 = torch.tensor([2.0, 1.0, 0.0])
    out = torch.empty_like(x2)
    torch.logaddexp(x2, y2, out=out)
    print(out)

if __name__ == "__main__":
    main()
