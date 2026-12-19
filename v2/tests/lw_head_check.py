"""CPU check of the cross-candidate head with a tiny random ModernBERT (no download): zero start, order invariance of the
head, loading an old checkpoint without head keys. Run from v2/: python tests/lw_head_check.py"""
import sys, types, torch, torch.nn as nn, torch.nn.functional as F
from transformers import ModernBertConfig, AutoModel
src = open('listwise_rerank.py').read()
cls = src[src.index('class Listwise'):src.index('cfg = AutoConfig')]
args = types.SimpleNamespace(cross_heads=4, cross_ff=64, cross_dropout=0.0)
g = dict(nn=nn, torch=torch, F=F, args=args); exec(cls, g); Listwise = g['Listwise']
cfg = ModernBertConfig(vocab_size=100, hidden_size=32, intermediate_size=64, num_hidden_layers=3, num_attention_heads=4,
                       pad_token_id=0, local_attention=8, global_attn_every_n_layers=3, max_position_embeddings=256)
torch.manual_seed(0)
base = Listwise(AutoModel.from_config(cfg, attn_implementation='sdpa')).eval()
new = Listwise(AutoModel.from_config(cfg, attn_implementation='sdpa'), cross_layers=2).eval()
miss, unexp = new.load_state_dict(base.state_dict(), strict=False)
assert not unexp and miss and all(m.startswith('cross') for m in miss), (miss, unexp)
K, L = 5, 60
ids = torch.randint(1, 100, (2, L)); mask = torch.ones_like(ids)
seg = torch.zeros_like(ids)
for j in range(K):
    seg[:, 10 + 10 * j: 18 + 10 * j] = j + 1
with torch.no_grad():
    a, b = base(ids, mask, seg, K), new(ids, mask, seg, K)
print('zero start max diff', float((a - b).abs().max())); assert torch.allclose(a, b, atol=1e-5)
nn.init.normal_(new.cross_out.weight, std=0.5)
with torch.no_grad():
    s = new(ids, mask, seg, K)
    pooled = torch.randn(2, K, 32); rvec = torch.randn(2, 32)
    x = torch.cat([rvec[:, None], pooled], 1); perm = torch.randperm(K)
    y1 = new.cross(x)[:, 1:]; y2 = new.cross(torch.cat([rvec[:, None], pooled[:, perm]], 1))[:, 1:]
print('head order invariance max diff', float((y1[:, perm] - y2).abs().max())); assert torch.allclose(y1[:, perm], y2, atol=1e-5)
print('scores differ from base after head init', float((s - a).abs().max()))
s.sum().backward() if False else None
new.train(); out = new(ids, mask, seg, K); F.cross_entropy(out, torch.tensor([0, 1])).backward()
assert new.cross.layers[0].self_attn.in_proj_weight.grad is not None
print('LW_HEAD_CHECK OK')
