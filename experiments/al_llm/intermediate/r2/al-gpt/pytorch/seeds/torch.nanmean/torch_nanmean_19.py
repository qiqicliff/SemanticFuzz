import torch
def main():
    data = torch.tensor([
        [float("nan"), float("nan")],
        [2.0, float("nan")],
        [float("nan"), 8.0],
    ])
    result = torch.nanmean(data, dim=1, keepdim=False, dtype=torch.float32)
    assert torch.isnan(result[0])
    assert torch.isclose(result[1], torch.tensor(2.0))
    assert torch.isclose(result[2], torch.tensor(8.0))
    retained = torch.nanmean(data, dim=1, keepdim=True)
    assert retained.shape == (3, 1)
    assert torch.isnan(retained[0, 0])
    assert torch.equal(retained[1], torch.tensor([2.0]))
    assert torch.equal(retained[2], torch.tensor([8.0]))
    all_columns = torch.nanmean(data, dim=0)
    assert torch.allclose(all_columns, torch.tensor([2.0, 8.0]), equal_nan=False)
    print(result)
    print(retained)
    print(all_columns)
if __name__ == "__main__":
    main()
