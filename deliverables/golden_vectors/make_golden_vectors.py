import argparse
import json
import os
import subprocess
import sys

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
sys.path[:0] = [p for p in (REPO, HERE) if p not in sys.path]

import vector_io
from kernel_trace import make_kernels, silu_trace, softmax_trace

SOFTMAX_STAGES = [
    ('x', 'bf16', 'input scores, one 256-row tile, row-major [rows, keys]'),
    ('row_max', 'bf16', 'max of each row [rows, 1]'),
    ('x_minus_max', 'bf16', 'x - row_max, computed in bf16'),
    ('raw_exp', 'int16', 'exponent e of x_minus_max after mantissa rounding, |d| ~ (1 + m/8) * 2^e; 0 where masked'),
    ('raw_mant', 'uint8', '3-bit mantissa m after round-half-to-even of the 1+3 bit significand'),
    ('lut_row', 'uint8', 'LUT row after the 8-wide slide clamp (exponent - min_exp)'),
    ('lut_col', 'uint8', 'LUT column after the slide clamp (mantissa)'),
    ('flags', 'uint8', 'bit0: x == row_max (exp_out forced to 1); bit1: exponent above the LUT (exp_out forced to 0); bit2: masked (exp_out forced to 0)'),
    ('exp_out', 'bf16', 'exp before normalization: lut[lut_row, lut_col] unless a flag overrides it'),
    ('row_sum', 'bf16', 'sum of exp_out over each row, bf16 [rows, 1]'),
    ('out', 'bf16', 'softmax output: exp_out / row_sum in bf16'),
]

SILU_STAGES = [
    ('x', 'bf16', 'input activations (gate_proj output), row-major [tokens, 11008]'),
    ('raw_exp', 'int16', 'exponent e after mantissa rounding, |x| ~ (1 + m/8) * 2^e'),
    ('raw_mant', 'uint8', '3-bit mantissa m after round-half-to-even'),
    ('lut_row', 'uint8', 'row in the positive LUT if x > 0, else in the negative LUT, after the slide clamp'),
    ('lut_col', 'uint8', 'column (mantissa) after the slide clamp'),
    ('flags', 'uint8', 'bit0: x == 0 (out 0); bit1: positive above LUT (out = x); bit2: positive below LUT (out 0); bit3: negative above LUT (out 0); bit4: negative below LUT (out 0); bit5: x < 0 (use neg LUT)'),
    ('out', 'bf16', 'SiLU output'),
]


def git_state(repo):
    try:
        head = subprocess.run(['git', '-C', repo, 'rev-parse', 'HEAD'], capture_output=True, text=True).stdout.strip()
        dirty = bool(subprocess.run(['git', '-C', repo, 'status', '--porcelain', '--untracked-files=no'],
                                    capture_output=True, text=True).stdout.strip())
        return {'commit': head, 'uncommitted_changes': dirty}
    except OSError:
        return {'commit': None, 'uncommitted_changes': None}


def synthetic_inputs(seed=0, rows=256, keys=4096, tokens=64, width=11008):
    g = torch.Generator().manual_seed(seed)
    scores = torch.randn(rows, keys, generator=g) * 3.0 + 2.0
    scores[:, ::7] -= 12.0
    first_query = keys - rows
    q = torch.arange(rows).view(-1, 1) + first_query
    k = torch.arange(keys).view(1, -1)
    scores = scores.to(torch.float16)
    scores[k.expand(rows, keys) > q.expand(rows, keys)] = torch.finfo(torch.float16).min
    acts = torch.randn(tokens, width, generator=g) * 1.5
    acts[:, ::97] *= 20.0
    acts[:, 1::13] *= 0.004
    acts[:, 5::211] = 0.0
    return {'softmax_in': scores, 'silu_in': acts.to(torch.float16),
            'meta': {'source': 'synthetic', 'seed': seed}}


def write_op(folder, trace, stages, write_hex):
    os.makedirs(folder, exist_ok=True)
    files = {}
    for name, kind, desc in stages:
        entry = vector_io.write_tensor(folder, name, trace[name], kind, write_hex)
        entry['description'] = desc
        files[name] = entry
    return files


def verify(kernel, raw_input, trace, nonlinear_name):
    got_raw = kernel.nonlinear(raw_input.clone())
    got_bf16 = kernel.nonlinear(trace['x'].clone())
    ok_raw = torch.equal(got_raw.to(torch.bfloat16), trace['out'])
    ok_bf16 = torch.equal(got_bf16.to(torch.bfloat16), trace['out'])
    if not (ok_raw and ok_bf16):
        raise SystemExit(f'{nonlinear_name}: trace output differs from the kernel '
                         f'(captured input match {ok_raw}, bf16 input match {ok_bf16}); refusing to write vectors')
    return {'kernel_output_bit_identical': True}


def main(argv=None):
    p = argparse.ArgumentParser()
    src = p.add_mutually_exclusive_group(required=True)
    src.add_argument('--capture', help='.pt file written by capture_llama.py')
    src.add_argument('--synthetic', action='store_true')
    p.add_argument('--out', required=True)
    p.add_argument('--exp_dim', type=int, default=10)
    p.add_argument('--sm_anchor', type=int, default=2)
    p.add_argument('--ffn_anchor', type=int, default=2)
    p.add_argument('--no_hex', action='store_true')
    args = p.parse_args(argv)

    out = os.path.abspath(args.out)
    capture = os.path.abspath(args.capture) if args.capture else None
    data = torch.load(capture, map_location='cpu') if capture else synthetic_inputs()
    sm, fn, sm_window, ffn_window = make_kernels(args.exp_dim, args.sm_anchor, args.ffn_anchor)
    write_hex = not args.no_hex

    sm_in = data['softmax_in']
    if sm_in.dim() != 2 or sm_in.shape[0] != sm_window.group_size:
        raise SystemExit(f'softmax input must be [{sm_window.group_size}, keys], got {list(sm_in.shape)}')
    sm_tr = softmax_trace(sm, sm_in)
    sm_check = verify(sm, sm_in, sm_tr, 'softmax')
    sm_files = write_op(os.path.join(out, 'softmax'), sm_tr, SOFTMAX_STAGES, write_hex)
    sm_files['lut'] = vector_io.write_tensor(os.path.join(out, 'softmax'), 'lut', sm.lut, 'bf16', write_hex)
    sm_files['lut']['description'] = (f'[exp_dim, 8] bf16; lut[r, m] = exp(-(1 + m/8) * 2^(min_exp + r)), '
                                      f'min_exp {sm.min_exp}, max_exp {sm.max_exp}')

    fn_in = data['silu_in']
    fn_tr = silu_trace(fn, fn_in)
    fn_check = verify(fn, fn_in, fn_tr, 'silu')
    fn_files = write_op(os.path.join(out, 'silu'), fn_tr, SILU_STAGES, write_hex)
    folder = os.path.join(out, 'silu')
    fn_files['pos_lut'] = vector_io.write_tensor(folder, 'pos_lut', fn.pos_lut, 'bf16', write_hex)
    fn_files['pos_lut']['description'] = (f'[exp_dim, 8] bf16; silu((1 + m/8) * 2^(pos_min_exp + r)), '
                                          f'pos_min_exp {fn.pos_min_exp}, max_pos_exp {fn.max_pos_exp}')
    fn_files['neg_lut'] = vector_io.write_tensor(folder, 'neg_lut', fn.neg_lut, 'bf16', write_hex)
    fn_files['neg_lut']['description'] = (f'[exp_dim, 8] bf16; silu(-(1 + m/8) * 2^(neg_min_exp + r)), '
                                          f'neg_min_exp {fn.neg_min_exp}, max_neg_exp {fn.max_neg_exp}')

    meta = {
        'source': data.get('meta', {}),
        'code': git_state(REPO),
        'torch': torch.__version__,
        'format': {'bin': 'raw little-endian, row-major; bf16 stored as its uint16 bit pattern',
                   'hex': 'one element per line, two\'s complement for signed kinds, same order as .bin'},
        'softmax': {'kernel': 'VLPSoftmax', 'exp_dim': sm.exp_dim, 'max_exp': sm.max_exp, 'min_exp': sm.min_exp,
                    'slide_width': sm.mant_dim, 'group_size': sm.window_size, 'lut_build': sm.lut_build,
                    'anchor': sm_window.anchor, 'check': sm_check, 'files': sm_files},
        'silu': {'kernel': 'VLPSilu', 'exp_dim': fn.exp_dim, 'max_pos_exp': fn.max_pos_exp,
                 'max_neg_exp': fn.max_neg_exp, 'pos_min_exp': fn.pos_min_exp, 'neg_min_exp': fn.neg_min_exp,
                 'slide_width': 8, 'group_size': fn.window_size, 'check': fn_check, 'files': fn_files},
    }
    with open(os.path.join(out, 'meta.json'), 'w') as f:
        json.dump(meta, f, indent=2)
    readme = os.path.join(HERE, 'README.md')
    if os.path.exists(readme):
        with open(readme) as src_f, open(os.path.join(out, 'README.md'), 'w') as dst_f:
            dst_f.write(src_f.read())
    print(f'softmax {list(sm_tr["x"].shape)} and silu {list(fn_tr["x"].shape)} vectors written to {out}; '
          f'both traces are bit-identical to the kernels', flush=True)
    return 0


if __name__ == '__main__':
    sys.exit(main())
