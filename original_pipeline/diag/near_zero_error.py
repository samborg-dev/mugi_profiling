import argparse
import csv
import math
import os
import sys

import torch

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
TAIL_VALUE = -12.0
ANCHORS = (2, 3)


def negative_bf16_grid(lo=-16.0, hi=-2.0 ** -10):
    values = torch.arange(-32768, -128, dtype=torch.int16).view(torch.bfloat16)
    keep = (values >= lo) & (values <= hi)
    return torch.sort(values[keep].float(), descending=True)[0].to(torch.bfloat16)


def tile_for(xs, group_size):
    n = xs.numel()
    tile = torch.full((group_size, n + 1), TAIL_VALUE, dtype=torch.bfloat16)
    tile[:, n] = 0.0
    tile[0, :n] = xs
    return tile


def sweep(exp_dim=10, anchors=ANCHORS):
    sys.path[:0] = [p for p in (REPO, os.path.join(REPO, 'deliverables', 'golden_vectors')) if p not in sys.path]
    from kernel_trace import make_kernels, softmax_trace
    xs = negative_bf16_grid()
    rows = {'x': xs.float(), 'exact': torch.exp(xs.double())}
    for anchor in anchors:
        sm, _, window, _ = make_kernels(exp_dim=exp_dim, sm_anchor=anchor)
        tr = softmax_trace(sm, tile_for(xs, window.group_size))
        rows[f'anchor{anchor}'] = tr['exp_out'][0, :xs.numel()].float()
        rows[f'anchor{anchor}_lut_row'] = tr['lut_row'][0, :xs.numel()]
        rows[f'anchor{anchor}_lut_col'] = tr['lut_col'][0, :xs.numel()]
    return rows


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument('--out', required=True)
    p.add_argument('--exp_dim', type=int, default=10)
    args = p.parse_args(argv)

    rows = sweep(args.exp_dim)
    exact = rows['exact']
    fields = ['x', 'exact'] + [f'{k}{a}{s}' for a in ANCHORS for k, s in
                               (('anchor', ''), ('rel_err_anchor', ''), ('anchor', '_lut_row'), ('anchor', '_lut_col'))]
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(fields)
        for i in range(rows['x'].numel()):
            line = [repr(float(rows['x'][i])), repr(float(exact[i]))]
            for a in ANCHORS:
                v = float(rows[f'anchor{a}'][i])
                line += [repr(v), repr((v - float(exact[i])) / float(exact[i])),
                         int(rows[f'anchor{a}_lut_row'][i]), int(rows[f'anchor{a}_lut_col'][i])]
            w.writerow(line)

    x = rows['x']
    a2, a3 = rows['anchor2'], rows['anchor3']
    near = x > -2.0 ** -4
    same_band = (x <= -2.0 ** -4) & (x >= -7.5)
    probe = int(torch.argmin((x + 0.001).abs()))
    print(f'{x.numel()} bf16 inputs in [-16, -2^-10] written to {args.out}')
    print(f'x = {float(x[probe])!r}: exact {math.exp(float(x[probe])):.5f}, '
          f'anchor 2 {float(a2[probe]):.5f}, anchor 3 {float(a3[probe]):.5f}')
    for a, v in ((2, a2), (3, a3)):
        rel = (v.double() - exact) / exact
        print(f'anchor {a}: worst relative error for x in (-1/16, 0): {float(rel[near].min()):+.4f}')
    print(f'identical outputs for x in [-7.5, -1/16]: {bool(torch.equal(a2[same_band], a3[same_band]))}')
    return 0


if __name__ == '__main__':
    sys.exit(main())
