import argparse
import torch
from attention_study.attention import inputs, reference, sdpa, flash
from scripts.benchmark_attention import workload

p=argparse.ArgumentParser()
p.add_argument('--backend',choices=['naive','sdpa','flash'],default='flash')
p.add_argument('--seq',type=int,default=2048)
p.add_argument('--head-dim',type=int,default=64)
p.add_argument('--causal',action='store_true')
p.add_argument('--direction',choices=['forward','backward'],default='forward')
p.add_argument('--warmup',type=int,default=5)
p.add_argument('--repeat',type=int,default=1)
a=p.parse_args()
base=inputs(1,a.seq,8,a.head_dim)
fn=workload({'naive':reference,'sdpa':sdpa,'flash':flash}[a.backend],base,a.causal,a.direction)
for _ in range(a.warmup): fn()
torch.cuda.synchronize()
torch.cuda.nvtx.range_push(f'{a.backend}_{a.direction}')
try:
    for _ in range(a.repeat): fn()
    torch.cuda.synchronize()
finally:
    torch.cuda.nvtx.range_pop()
