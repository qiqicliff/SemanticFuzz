import torch

def main():
    input_data = torch.tensor([[float("nan"), float("nan")], [2.0, 6.0]])
    result = torch.nanmean(input_data, dim=1, keepdim=False)
    assert torch.isnan(result[0])
    assert torch.equal(result[1], torch.tensor(4.0))
    assert result.shape == torch.Size([2])
    all_nan = torch.tensor([[float("nan"), float("nan"), float("nan")]])
    all_nan_result = torch.nanmean(all_nan, dim=1)
    assert torch.isnan(all_nan_result).all()
    print(result)
    print(all_nan_result)

if __name__ == "__main__":
    main()
    print("all-NaN reduction behavior passed")
    print("NaN count:", torch.isnan(torch.nanmean(torch.tensor([[float("nan")]]), dim=1)).sum().item())
    print("done")
