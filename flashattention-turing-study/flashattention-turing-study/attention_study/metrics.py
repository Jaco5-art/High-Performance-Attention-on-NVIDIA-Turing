import csv
from pathlib import Path
import torch


def error_metrics(actual, expected):
    a, e = actual.float(), expected.float()
    diff = a - e
    return dict(max_abs=diff.abs().max().item(), mae=diff.abs().mean().item(),
                rmse=diff.square().mean().sqrt().item(),
                relative_l2=(diff.norm() / e.norm().clamp_min(1e-12)).item(),
                finite=bool(torch.isfinite(a).all()),
                allclose=bool(torch.allclose(a,e,atol=2e-3,rtol=2e-3)))


def write_csv(path, rows):
    if not rows:
        return
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = list(dict.fromkeys(k for row in rows for k in row))
    with path.open('w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)
