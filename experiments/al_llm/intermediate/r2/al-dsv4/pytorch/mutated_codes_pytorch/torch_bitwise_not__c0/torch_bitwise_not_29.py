import torch

def main():
    input_tensor = torch.tensor([1, -2, 3, 0], dtype=torch.int32)
    out_tensor = torch.empty_like(input_tensor)
    result = torch.bitwise_not(input_tensor, out=out_tensor)
    print("Input:", input_tensor)
    print("Out tensor:", out_tensor)
    print("Result:", result)
    expected = torch.tensor([-2, 1, -4, -1], dtype=torch.int32)
    assert torch.equal(out_tensor, expected)
    assert result is out_tensor
    print("Test passed!")

if __name__ == "__main__":
    main()
