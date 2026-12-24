import torch

# 测试 dim=None, correction=0, keepdim=False
input_data = torch.tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
result1 = torch.var(input_data, correction=0, keepdim=False)
assert result1.dim() == 0

# 测试 dim=0, correction=1, keepdim=False
result2 = torch.var(input_data, dim=0, correction=1, keepdim=False)
assert result2.shape == torch.Size([3])

# 测试 dim=0, correction=1, keepdim=True
result3 = torch.var(input_data, dim=0, correction=1, keepdim=True)
assert result3.shape == torch.Size([1, 3])

# 测试 dim=1, correction=0, keepdim=True
result4 = torch.var(input_data, dim=1, correction=0, keepdim=True)
assert result4.shape == torch.Size([2, 1])

# 测试 out 参数
out_tensor = torch.empty(3)
torch.var(input_data, dim=0, correction=1, keepdim=False, out=out_tensor)
assert out_tensor.shape == torch.Size([3])

# 测试高维输入
input_high_dim = torch.randn(2, 3, 4, 5)
result5 = torch.var(input_high_dim, dim=(1, 2), correction=1, keepdim=True)
assert result5.shape == torch.Size([2, 1, 1, 5])

# 测试非浮点类型（应抛出错误）
try:
    torch.var(torch.tensor([[1, 2], [3, 4]], dtype=torch.int32), dim=0)
    assert False, "Expected RuntimeError for non-floating input"
except RuntimeError:
    pass

# 测试无效 dim
try:
    torch.var(input_data, dim=5, correction=1)
    assert False, "Expected IndexError for out-of-bounds dim"
except IndexError:
    pass

# 测试 correction 为负数
result6 = torch.var(input_data, dim=0, correction=-1, keepdim=False)
assert result6.shape == torch.Size([3])