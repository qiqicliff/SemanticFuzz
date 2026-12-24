import torch as _fctx_T
def _fctx_main():
    import torch

    input_tensor = torch.tensor([1, -2, 3, 0], dtype=torch.int32)
    result = torch.bitwise_not(input_tensor)
    assert result.shape == input_tensor.shape
    assert result.dtype == input_tensor.dtype
    assert torch.all(result != input_tensor)

    out_tensor = torch.empty_like(input_tensor)
    torch.bitwise_not(input_tensor, out=out_tensor)
    assert torch.equal(result, out_tensor)

_fctx_main = _fctx_T.compile(_fctx_main)
_fctx_main()
