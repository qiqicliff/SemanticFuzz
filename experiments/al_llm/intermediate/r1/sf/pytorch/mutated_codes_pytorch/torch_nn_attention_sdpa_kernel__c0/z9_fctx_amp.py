import torch as _fctx_T
with _fctx_T.amp.autocast(device_type='cpu', dtype=_fctx_T.bfloat16):
    import torch

    x = torch.randn(2, 4, 16, 32, dtype=torch.float32, device="cpu")
    y = torch.randn(2, 4, 16, 32, dtype=torch.float32, device="cpu")
    z = torch.randn(2, 4, 16, 32, dtype=torch.float32, device="cpu")

    with torch.nn.attention.sdpa_kernel([torch.nn.attention._SDPBackend.MATH]):
        output = torch.nn.functional.scaled_dot_product_attention(x, y, z)

    assert output.shape == x.shape
    assert output.dtype == x.dtype
    assert not torch.isnan(output).any()
    assert not torch.isinf(output).any()
