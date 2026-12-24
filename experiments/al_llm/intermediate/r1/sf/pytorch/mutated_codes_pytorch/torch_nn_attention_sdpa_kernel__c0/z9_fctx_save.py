import torch as _fctx_T
import io as _fctx_io
_fctx_buf = _fctx_io.BytesIO()
try:
    _fctx_T.save(_fctx_T.tensor([1.0, 2.0]), _fctx_buf)
    _fctx_buf.seek(0)
    _fctx_T.load(_fctx_buf)
except Exception:
    pass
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
