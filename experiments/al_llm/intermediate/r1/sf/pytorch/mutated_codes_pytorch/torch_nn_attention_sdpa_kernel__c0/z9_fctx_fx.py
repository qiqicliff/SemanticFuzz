import torch as _fctx_T

def _fctx_main():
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

try:
    _fctx_gm = _fctx_T.fx.symbolic_trace(_fctx_main)
except Exception:
    _fctx_gm = None
if _fctx_gm is not None:
    try:
        _fctx_gm.forward()
    except Exception:
        pass
