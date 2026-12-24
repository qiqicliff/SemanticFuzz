import torch

input_tensor = torch.randn(3, 4, 5, dtype=torch.float32, device="cpu")
model = torch.nn.Linear(4, 2)
optimizer = torch.optim.Adam(model.parameters(), lr=0.01)

try:
    noise = torch.randn_like(input_tensor, dtype=torch.float32, layout=torch.strided, device="cpu", requires_grad=False)
except Exception:
    pass

try:
    optimizer.zero_grad()
    output = model(input_tensor[:, :4])
    loss = torch.sum(output)
    loss.backward()
    optimizer.step()
except Exception:
    pass
