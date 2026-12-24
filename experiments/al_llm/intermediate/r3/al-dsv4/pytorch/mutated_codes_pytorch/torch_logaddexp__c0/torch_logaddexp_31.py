import torch

def main():
    x = torch.tensor([1.0, 2.0, 3.0])
    y = torch.tensor([2.0, 3.0, 4.0])

    result = torch.logaddexp(x, y)
    expected = torch.log(torch.exp(x) + torch.exp(y))

    print("Input x:", x)
    print("Input y:", y)
    print("Result:", result)
    print("Expected:", expected)

    diff = torch.abs(result - expected)
    print("Diff:", diff)

    assert torch.allclose(result, expected)

    print("Test passed.")

if __name__ == "__main__":
    main()
