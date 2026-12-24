import torch
def main():
    values = torch.tensor([7, -7, 8, -8, 9, -9], dtype=torch.int64)
    divisors = torch.tensor([3, 3, 3, 3, -4, -4], dtype=torch.int64)
    true_division = torch.div(values, divisors)
    torch.testing.assert_close(
        true_division,
        torch.tensor([7 / 3, -7 / 3, 8 / 3, -8 / 3, -2.25, 2.25])
    )
    floor_result = torch.div(values, divisors, rounding_mode="floor")
    expected_floor = torch.tensor([2, -3, 2, -3, -3, 2], dtype=torch.int64)
    torch.testing.assert_close(floor_result, expected_floor)
    trunc_result = torch.div(values, divisors, rounding_mode="trunc")
    expected_trunc = torch.tensor([2, -2, 2, -2, -2, 2], dtype=torch.int64)
    torch.testing.assert_close(trunc_result, expected_trunc)
    assert floor_result.dtype == torch.int64
    assert trunc_result.dtype == torch.int64
    assert torch.equal(floor_result, torch.floor(true_division).to(torch.int64))
    print(true_division)
    print(floor_result)
    print(trunc_result)
if __name__ == "__main__":
    main()
