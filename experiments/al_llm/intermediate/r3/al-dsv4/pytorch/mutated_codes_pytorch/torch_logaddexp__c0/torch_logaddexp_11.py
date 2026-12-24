import torch
def main():
    x = torch.tensor([0.1, 0.2, 0.3], dtype=torch.float64)
    y = torch.tensor([0.4, 0.5, 0.6], dtype=torch.float64)
    result = torch.logaddexp(x, y)
    print(result)
    print(result.dtype)
    a = torch.tensor([], dtype=torch.float32)
    b = torch.tensor([], dtype=torch.float32)
    empty_result = torch.logaddexp(a, b)
    print(empty_result.shape)
    c = torch.tensor([[1.0, 2.0], [3.0, 4.0]])
    d = torch.tensor([0.5, 1.5])
    row_result = torch.logaddexp(c, d)
    print(row_result)
    e = torch.tensor([1.0, 2.0])
    f = torch.tensor([3.0, 4.0])
    out = torch.empty(2)
    torch.logaddexp(e, f, out=out)
    print(out)

if __name__ == "__main__":
    main()
