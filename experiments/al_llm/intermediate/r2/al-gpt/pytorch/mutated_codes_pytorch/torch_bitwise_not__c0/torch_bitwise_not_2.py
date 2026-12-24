import torch

def main():
    input_tensor = torch.tensor([True, False, True, False], dtype=torch.bool)
    result = torch.bitwise_not(input_tensor)
    expected = torch.tensor([False, True, False, True], dtype=torch.bool)
    assert torch.equal(result, expected)
    assert result.dtype == torch.bool
    assert result.shape == (4,)
    assert bool(result[0]) is False
    assert bool(result[1]) is True
    print(result)

if __name__ == "__main__":
    main()
