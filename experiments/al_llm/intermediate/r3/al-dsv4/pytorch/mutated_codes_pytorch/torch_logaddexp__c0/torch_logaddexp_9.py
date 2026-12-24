import torch

def main():
    x = torch.tensor([-1000.0, -2000.0, -3000.0])
    y = torch.tensor([-1000.0, -2000.0, -3000.0])
    out = torch.empty_like(x)
    result = torch.logaddexp(x, y, out=out)
    print(result)
    print(out is result)
    print(result)

    z = torch.tensor([-float('inf'), -float('inf')])
    w = torch.tensor([0.0, -float('inf')])
    inf_result = torch.logaddexp(z, w)
    print(inf_result)

    a = torch.tensor([1.0, 2.0])
    b = torch.tensor([3.0, 4.0])
    c = torch.logaddexp(a, b)
    print(c)

if __name__ == "__main__":
    main()
