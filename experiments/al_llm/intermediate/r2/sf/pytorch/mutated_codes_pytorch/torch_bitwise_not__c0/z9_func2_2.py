import torch
import tempfile
import os

input_tensor = torch.tensor([1, -2, 3, 0], dtype=torch.int32)

try:
    result = torch.bitwise_not(input_tensor)
except Exception:
    pass

with tempfile.NamedTemporaryFile(delete=False) as tmp:
    tmp_path = tmp.name

try:
    torch.save(result, tmp_path)
except Exception:
    pass

try:
    loaded = torch.load(tmp_path)
    result2 = torch.bitwise_not(loaded)
except Exception:
    pass

os.unlink(tmp_path)
