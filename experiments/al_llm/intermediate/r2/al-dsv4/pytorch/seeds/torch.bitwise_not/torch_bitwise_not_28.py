import torch

def main():
    input_tensor = torch.tensor([True, False, True, False])
    print("Original tensor:")
    print(input_tensor)
    result = torch.bitwise_not(input_tensor)
    print("After bitwise_not:")
    print(result)
    expected = torch.tensor([False, True, False, True])
    assert result.dtype == torch.bool
    assert torch.equal(result, expected)
    print("Test passed!")

if __name__ == "__main__":
    main()
