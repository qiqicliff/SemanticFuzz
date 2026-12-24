import torch as _fctx_T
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
for _nm, _v in list(globals().items()):
    if _nm.startswith('_fctx'):
        continue
    try:
        if _fctx_T.is_tensor(_v) and _v.numel() > 0:
            _w = _v.clone()
            _w2 = _w.reshape(-1)
            _w3 = _w2.reshape(_w.shape)
            _w4 = _w.transpose(0, 1) if _w.dim() > 1 else _w
            _w5 = _w4.contiguous()
            _w6 = _w5.flatten()
            break
    except Exception:
        pass
