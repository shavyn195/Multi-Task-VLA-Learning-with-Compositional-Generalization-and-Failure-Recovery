"""Architecture check only. No pretrained performance claims."""

from smol import *

torch.manual_seed(42)
net, ids = build(False)
x = torch.rand(1, 2, 3, 256, 256, device="cuda")
s = torch.zeros(1, 8, device="cuda")
b = make(x, s, ids, 0, 1)
b["action"] = torch.randn(1, H, 7, device="cuda")
with torch.autocast("cuda", dtype=torch.bfloat16):
    loss, _ = net(b.copy())
loss.backward()
assert torch.isfinite(loss)
assert any(p.grad is not None for p in net.parameters())
net.eval()
with torch.no_grad():
    a = net.predict_action_chunk(make(x, s, ids, 0, 1))
assert a.shape == (1, H, 7) and torch.isfinite(a).all()
print("OK", a.shape, torch.cuda.max_memory_allocated() / 2**20)
