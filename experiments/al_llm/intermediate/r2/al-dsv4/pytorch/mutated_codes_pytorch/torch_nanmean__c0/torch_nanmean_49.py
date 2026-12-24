import torch

def main():
    input_data = torch.tensor([[1.0, float('nan'), 3.0], [4.0, 5.0, float('nan')]])
    result = torch.nanmean(input_data, dim=1, keepdim=False, dtype=torch.float32)
    print("Input tensor:")
    print(input_data)
    print("NaN mean along dim=1, keepdim=False:")
    print(result)
    print("Result shape:", result.shape)
    print("Expected: [2.0, 4.5]")
    expected = torch.tensor([2.0, 4.5], dtype=torch.float32)
    assert result.dtype == torch.float32
    assert result.shape == expected.shape
    assert torch.allclose(result, expected)
    print("Assertions passed.")
    print("Test completed successfully.")
    return result

if __name__ == "__main__":
    main()
