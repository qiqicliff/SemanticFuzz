import torch

def main():
    input_data = torch.tensor([[1.0, float("nan"), 3.0], [4.0, 5.0, float("nan")]])
    result = torch.nanmean(input_data, dim=1, keepdim=False, dtype=torch.float32)
    expected = torch.tensor([2.0, 4.5], dtype=torch.float32)
    assert result.dtype == torch.float32
    assert torch.allclose(result, expected, equal_nan=True)
    assert result.shape == torch.Size([2])
    print(result)

if __name__ == "__main__":
    main()
    print("torch.nanmean basic reduction passed")
    print("shape:", torch.nanmean(torch.ones(2, 3), dim=1).shape)
    print("dtype:", torch.nanmean(torch.ones(2, 3), dtype=torch.float32).dtype)
    print("done")
