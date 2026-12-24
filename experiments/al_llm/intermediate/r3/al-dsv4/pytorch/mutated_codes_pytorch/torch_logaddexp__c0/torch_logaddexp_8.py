import torch

def main():
    x = torch.tensor([1.0, 2.0, 3.0])
    y = torch.tensor([2.0, 3.0, 4.0])
    result = torch.logaddexp(x, y)
    print(result)

    expected = torch.log(torch.exp(x) + torch.exp(y))
    print(torch.allclose(result, expected))

    a = torch.tensor([[1.0], [2.0]])
    b = torch.tensor([0.5, 1.5, 2.5])
    broadcast_result = torch.logaddexp(a, b)
    print(broadcast_result)
    print(broadcast_result.shape)
    scalar_x = torch.tensor(0.0)
    scalar_y = torch.tensor(0.0)
    scalar_result = torch.logaddexp(scalar_x, scalar_y)
    print(scalar_result)

if __name__ == "__main__":
    main()
