import torch

def main():
    input_tensor = torch.tensor([1, -2, 3, 0], dtype=torch.int32)
    result = torch.bitwise_not(input_tensor)
    expected = torch.tensor([-2, 1, -4, -1], dtype=torch.int32)
    assert torch.equal(result, expected)
    assert result.dtype == torch.int32
    assert result.shape == input_tensor.shape
    values = result.tolist()
    assert values == [-2, 1, -4, -1]
    print(result)

if __name__ == "__main__":
    main()
