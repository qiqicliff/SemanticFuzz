import torch
import tempfile
import os

tensor = torch.tensor([3.0, 1.0, 4.0, 2.0], requires_grad=True)
with tempfile.NamedTemporaryFile(delete=False) as f:
    temp_path = f.name
    torch.save(tensor, temp_path)

loaded_tensor = torch.load(temp_path)
os.unlink(temp_path)

try:
    min_val, min_idx = torch.min(loaded_tensor, dim=0, keepdim=False)
except Exception:
    pass

assert min_val.shape == ()
assert min_idx.shape == ()
assert min_val.dtype == torch.float32
assert min_idx.dtype == torch.int64
