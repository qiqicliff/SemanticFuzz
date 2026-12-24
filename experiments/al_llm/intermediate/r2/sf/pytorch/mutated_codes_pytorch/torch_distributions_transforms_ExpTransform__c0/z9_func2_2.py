import torch
from torch.distributions.transforms import ExpTransform
import tempfile
import os

temp_file = tempfile.NamedTemporaryFile(delete=False)
temp_path = temp_file.name
temp_file.close()

x = torch.tensor([1.0, 2.0, -1.0], dtype=torch.float32)
transform = ExpTransform(cache_size=1)
y = transform(x)

try:
    torch.save(transform, temp_path)
    loaded_transform = torch.load(temp_path)
    recovered = loaded_transform.inverse(y)
except Exception:
    pass

os.unlink(temp_path)
