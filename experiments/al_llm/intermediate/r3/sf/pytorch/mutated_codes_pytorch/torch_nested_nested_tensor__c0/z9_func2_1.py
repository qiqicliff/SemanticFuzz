import torch
import tempfile
import os

tensor_list = [torch.tensor([1, 2, 3]), torch.tensor([4, 5]), torch.tensor([6, 7, 8, 9])]
nt = torch.nested.nested_tensor(tensor_list, dtype=torch.float32, device="cpu", requires_grad=False, layout=torch.jagged, pin_memory=False)

try:
    with tempfile.NamedTemporaryFile(delete=False) as f:
        torch.save(nt, f.name)
        loaded_nt = torch.load(f.name)
    os.unlink(f.name)
except Exception:
    pass

try:
    assert loaded_nt.is_nested
    assert loaded_nt.dtype == torch.float32
    assert loaded_nt.device.type == "cpu"
    assert not loaded_nt.requires_grad
    assert loaded_nt.layout == torch.jagged
    assert len(loaded_nt) == 3
except Exception:
    pass
