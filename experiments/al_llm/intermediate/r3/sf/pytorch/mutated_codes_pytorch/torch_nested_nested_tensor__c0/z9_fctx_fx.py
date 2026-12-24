import torch as _fctx_T

def _fctx_main():
    import torch

    tensor_list = [torch.tensor([1, 2, 3]), torch.tensor([4, 5]), torch.tensor([6, 7, 8, 9])]
    nt = torch.nested.nested_tensor(tensor_list, dtype=torch.float32, device="cpu", requires_grad=False, layout=torch.jagged, pin_memory=False)

    assert nt.is_nested
    assert nt.dtype == torch.float32
    assert nt.device.type == "cpu"
    assert not nt.requires_grad
    assert nt.layout == torch.jagged
    assert len(nt) == 3
    assert nt[0].shape == (3,)
    assert nt[1].shape == (2,)
    assert nt[2].shape == (4,)

try:
    _fctx_gm = _fctx_T.fx.symbolic_trace(_fctx_main)
except Exception:
    _fctx_gm = None
if _fctx_gm is not None:
    try:
        _fctx_gm.forward()
    except Exception:
        pass
