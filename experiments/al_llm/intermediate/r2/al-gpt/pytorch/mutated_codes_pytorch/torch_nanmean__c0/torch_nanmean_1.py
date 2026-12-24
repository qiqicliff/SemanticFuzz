import torch
input_data = torch.tensor([
    [2.0, 4.0, 6.0],
    [1.5, 3.5, 5.5]
])
nanmean_result = torch.nanmean(
    input_data,
    dim=0,
    keepdim=True
)
mean_result = torch.mean(
    input_data,
    dim=0,
    keepdim=True
)
print("nanmean:", nanmean_result)
print("mean:", mean_result)
print("same:", torch.equal(nanmean_result, mean_result))
print("shape:", nanmean_result.shape)
print("dtype:", nanmean_result.dtype)
