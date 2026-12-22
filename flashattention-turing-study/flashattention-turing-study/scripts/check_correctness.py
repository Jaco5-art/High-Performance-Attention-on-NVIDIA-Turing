import argparse
import itertools
import torch
from attention_study.attention import inputs, reference, tiled_attention, flash
from attention_study.metrics import error_metrics, write_csv


def run_case(b, n, d, hk, causal, backend):
    base = inputs(b,n,8,d,hk)
    do = torch.randn_like(base[0])
    ref_x = tuple(t.float().requires_grad_() for t in base)
    test_x = tuple(t.detach().clone().requires_grad_() for t in base)
    ref_o = reference(*ref_x, causal=causal)
    out = backend(*test_x, causal=causal)
    ref_g = torch.autograd.grad(ref_o, ref_x, do.float())
    test_g = torch.autograd.grad(out, test_x, do.to(out.dtype))
    common = dict(batch=b, seq=n, head_dim=d, q_heads=8, kv_heads=hk, causal=causal, backend=backend.__name__)
    return [dict(common, tensor=name, **error_metrics(a,e)) for name,a,e in
            zip(('out','dq','dk','dv'),(out,*test_g),(ref_o,*ref_g))]


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--full', action='store_true')
    p.add_argument('--include-tiled', action='store_true')
    p.add_argument('--output', default='results/correctness_results.csv')
    a = p.parse_args()
    if not torch.cuda.is_available():
        raise SystemExit('CUDA device required; run CPU reference tests separately.')
    torch.manual_seed(42)
    torch.backends.cuda.matmul.allow_tf32 = False
    grid = itertools.product([1,2] if a.full else [1], [128,129,512,1024] if a.full else [129],
                             [64,96,128] if a.full else [64], [8,2], [False,True])
    rows = []
    for b,n,d,hk,c in grid:
        for backend in ([flash,tiled_attention] if a.include_tiled else [flash]):
            try:
                rows.extend(run_case(b,n,d,hk,c,backend))
            except (RuntimeError, ValueError) as exc:
                rows.append(dict(batch=b,seq=n,head_dim=d,kv_heads=hk,causal=c,backend=backend.__name__,error=str(exc)))
    write_csv(a.output,rows)
    fail = sum(bool(r.get('error')) or not r.get('finite',False) or not r.get('allclose',False) for r in rows)
    print(f'{len(rows)} tensor/case records; {fail} outside screening tolerance or failed. {a.output}')
    raise SystemExit(int(fail > 0))

if __name__ == '__main__':
    main()
