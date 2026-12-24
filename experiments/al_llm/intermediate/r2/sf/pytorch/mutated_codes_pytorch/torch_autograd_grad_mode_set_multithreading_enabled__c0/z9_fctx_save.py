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

x = torch.randn(3, 3, requires_grad=True)
y = x ** 2
z = y.sum()

torch.autograd.grad_mode.set_multithreading_enabled(True)
z.backward()
grad1 = x.grad.clone()

torch.autograd.grad_mode.set_multithreading_enabled(False)
x.grad.zero_()
z.backward()
grad2 = x.grad.clone()

assert grad1.shape == grad2.shape
assert grad1.dtype == grad2.dtype
assert torch.allclose(grad1, grad2, atol=1e-6)
