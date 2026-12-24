import torch

def main():
    input_tensor = torch.tensor([[0, 1], [-1, 2]], dtype=torch.int64)
    transposed = input_tensor.t()
    result = torch.bitwise_not(transposed)
    expected = torch.tensor([[-1, 0], [-2, -3]], dtype=torch.int64)
    assert torch.equal(result, expected)
    assert result.shape == (2, 2)
    assert result.dtype == torch.int64
    assert result.is_contiguous()
    assert result.tolist() == [[-1, 0], [-2, -3]]
    print(result)

if __name__ == "__main__":
    main()
