import torch as _fctx_T

def _fctx_main():
    import torch
    import torch.optim as optim

    model = torch.nn.Linear(2, 1)
    optimizer = optim.SGD(model.parameters(), lr=0.1)
    scheduler = torch.optim.lr_scheduler.ExponentialLR(optimizer, gamma=0.9, verbose=False, last_epoch=-1)

    initial_lr = optimizer.param_groups[0]['lr']
    for _ in range(5):
        optimizer.step()
        scheduler.step()
        current_lr = optimizer.param_groups[0]['lr']
        assert current_lr < initial_lr
        initial_lr = current_lr

try:
    _fctx_gm = _fctx_T.fx.symbolic_trace(_fctx_main)
except Exception:
    _fctx_gm = None
if _fctx_gm is not None:
    try:
        _fctx_gm.forward()
    except Exception:
        pass
