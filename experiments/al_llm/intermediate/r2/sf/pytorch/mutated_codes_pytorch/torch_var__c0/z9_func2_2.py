import torch
import tempfile
import os

input_data = torch.tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])

try:
    temp_file = tempfile.NamedTemporaryFile(delete=False)
    temp_path = temp_file.name
    temp_file.close()
    
    var_result = torch.var(input_data, dim=0, correction=1, keepdim=False)
    torch.save(var_result, temp_path)
    loaded_result = torch.load(temp_path)
    os.unlink(temp_path)
except Exception:
    pass

result = torch.var(input_data, dim=0, correction=1, keepdim=False)
assert result.shape == (3,)
assert result.dtype == torch.float32
assert not torch.isnan(result).any()
assert (result >= 0).all()
