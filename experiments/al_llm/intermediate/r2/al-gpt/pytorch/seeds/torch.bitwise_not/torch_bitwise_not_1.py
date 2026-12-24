import torch

def main():
    input_tensor = torch.tensor([0, 1, 127, 255], dtype=torch.uint8)
    output_tensor = torch.empty_like(input_tensor)
    result = torch.bitwise_not(input_tensor, out=output_tensor)
    expected = torch.tensor([255, 254, 128, 0], dtype=torch.uint8)
    assert result is output_tensor
    assert torch.equal(result, expected)
    assert result.dtype == torch.uint8
    assert result.numel() == 4
    print(result.tolist())

if __name__ == "__main__":
    main()
