import torch as _fctx_T
with _fctx_T.amp.autocast(device_type='cpu', dtype=_fctx_T.bfloat16):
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
