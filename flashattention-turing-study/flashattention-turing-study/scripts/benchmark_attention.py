import argparse
import itertools
import statistics
import torch
from attention_study.attention import inputs, reference, sdpa, flash
from attention_study.metrics import write_csv


def measure(fn, warmup, repeat, rounds):
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    samples = []
    for _ in range(rounds):
        events = [(torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)) for _ in range(repeat)]
        for start,end in events:
            start.record()
            fn()
            end.record()
        torch.cuda.synchronize()
        samples.extend(s.elapsed_time(e) for s,e in events)
    torch.cuda.reset_peak_memory_stats()
    before = torch.cuda.memory_allocated()
    result = fn()
    torch.cuda.synchronize()
    extra = torch.cuda.max_memory_allocated() - before
    del result
    return dict(mean_ms=statistics.mean(samples),median_ms=statistics.median(samples),
                p95_ms=sorted(samples)[max(0,__import__('math').ceil(.95*len(samples))-1)],
                peak_extra_bytes=extra,samples=len(samples))


def workload(backend, base, causal, direction):
    if direction == 'forward':
        @torch.no_grad()
        def run():
            return backend(*base,causal=causal)
        return run
    x = tuple(t.detach().requires_grad_() for t in base)
    out = backend(*x,causal=causal)
    do = torch.ones_like(out)
    # Backward only: forward graph constructed once outside the timed interval.
    def run():
        return torch.autograd.grad(out,x,do,retain_graph=True)
    return run


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--full',action='store_true')
    p.add_argument('--warmup',type=int,default=20)
    p.add_argument('--repeat',type=int,default=100)
    p.add_argument('--rounds',type=int,default=3)
    p.add_argument('--include-naive',action='store_true')
    p.add_argument('--output',default='results/benchmark_results.csv')
    a=p.parse_args()
    if not torch.cuda.is_available():
        raise SystemExit('CUDA required')
    if min(a.repeat,a.rounds) < 1 or a.warmup < 0:
        p.error('Invalid repetition counts')
    rows=[]
    grid=itertools.product([1,2,4] if a.full else [1], [128,256,512,1024,2048,4096] if a.full else [512,2048],
                           [64,96,128] if a.full else [64], [False,True], ['forward','backward'])
    for b,n,d,c,direction in grid:
        base=inputs(b,n,8,d)
        case=dict(batch=b,seq=n,heads=8,head_dim=d,causal=c,direction=direction)
        case_rows=[]
        for name,backend in [('sdpa_efficient',sdpa),('flash_turing',flash)]+([('naive',reference)] if a.include_naive else []):
            fn=None
            try:
                fn=workload(backend,base,c,direction)
                result=measure(fn,a.warmup,a.repeat,a.rounds)
                case_rows.append(dict(case,backend=name,status='ok',**result))
            except RuntimeError as exc:
                case_rows.append(dict(case,backend=name,status='error',error=str(exc)))
            finally:
                del fn
                torch.cuda.empty_cache()
        baseline=next((r['median_ms'] for r in case_rows if r['backend']=='sdpa_efficient' and r['status']=='ok'),None)
        if baseline is not None:
            for r in case_rows:
                if r['status']=='ok':
                    r['speedup_vs_sdpa']=baseline/r['median_ms']
        rows.extend(case_rows)
        write_csv(a.output,rows)
    print(a.output)

if __name__=='__main__':
    main()
