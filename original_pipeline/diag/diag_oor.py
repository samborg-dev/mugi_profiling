import argparse
import csv
import math
import os
import sys
import tempfile
from collections import defaultdict

import torch

MASK_THRESHOLD = -65500.0
SEED_PPL_8DOC = 3.9108295166396467
REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

SM_CATS = ('sm_above_lut', 'sm_below_slide', 'sm_below_lut')
FFN_LUT_CATS = ('ffn_pos_above', 'ffn_pos_below', 'ffn_neg_above', 'ffn_neg_below')
FFN_CATS = FFN_LUT_CATS + ('ffn_below_slide',)

MODES = {
    'as_is': {},
    'exact_sm_above': {'sm_above_lut': 'exact'},
    'exact_sm_below': {'sm_below_slide': 'exact', 'sm_below_lut': 'exact'},
    'exact_ffn_lut': {c: 'exact' for c in FFN_LUT_CATS},
    'exact_ffn_slide': {'ffn_below_slide': 'exact'},
    'exact_all': {c: 'exact' for c in SM_CATS + FFN_CATS},
    'alt_sm_below_one': {'sm_below_slide': 'one', 'sm_below_lut': 'one'},
    'alt_ffn_below_half': {'ffn_pos_below': 'half', 'ffn_neg_below': 'half'},
    'alt_ffn_slide_zero': {'ffn_below_slide': 'zero'},
    'shift_anchor3': {},
    'edge_sm_above': {'sm_above_lut': 'edge'},
    'const9_sm_above': {'sm_above_lut': math.exp(-9)},
    'const10_sm_above': {'sm_above_lut': math.exp(-10)},
}

SM_ANCHOR = {'shift_anchor3': 3}
DEFAULT_SM_ANCHOR = 2

FIELDS = ['exp_dim', 'sm_anchor', 'mode', 'ppl', 'gain_vs_as_is', 'paired_ci_low', 'paired_ci_high',
          'num_batches', 'n_tokens', 'input_hash', 'wall_s', 'batch_losses']
STAT_FIELDS = ['exp_dim', 'mode', 'sm_anchor', 'layer', 'site', 'category', 'count', 'n_unmasked', 'fraction',
               'exact_mass_per_row', 'exact_mean_value']

ERR_EDGES = (-16.0, -8.0, -4.0, -2.0, -1.0, -0.5, -0.25, -0.125, -0.0625, -0.03125, -0.015625)
ERR_BINS = len(ERR_EDGES) + 2
ERR_SUMS = ('count', 'err', 'abs_err', 'rel_err', 'abs_rel_err', 'exact', 'prob', 'prob_err', 'abs_prob_err')
ROW_SUMS = ('rows', 'top_prob_exact', 'top_prob_err', 'abs_top_prob_err', 'row_l1')
ERR_FIELDS = ['exp_dim', 'mode', 'sm_anchor', 'layer', 'bin', 'x_lo', 'x_hi', 'count', 'fraction_of_unmasked',
              'mean_err', 'mean_abs_err', 'mean_rel_err', 'mean_abs_rel_err', 'exact_mass_per_row',
              'prob_err_per_row', 'abs_prob_err_per_row']
ROW_FIELDS = ['exp_dim', 'mode', 'sm_anchor', 'layer', 'rows', 'mean_top_prob_exact', 'mean_top_prob_err',
              'mean_abs_top_prob_err', 'mean_row_l1']
ERR_CHUNK_ROWS = 8192

STATE = {'mode': {}, 'stats': False, 'counts': None, 'mass': None, 'rows': None, 'raw': None,
         'err': None, 'row_err': None}


def softmax_categories(self, raw, window_exp, max_exp_mask, masked, zero):
    live = ~masked & ~zero
    above = max_exp_mask & live
    clamped_up = live & ~above & (raw < window_exp)
    return {
        'sm_above_lut': above,
        'sm_below_slide': clamped_up & (raw >= self.min_exp),
        'sm_below_lut': clamped_up & (raw < self.min_exp),
        'sm_above_slide_in_lut': live & ~above & (raw > window_exp),
    }


def softmax_nonlinear(self, attn_weights, dim=-1, dtype=torch.bfloat16):
    if self.lut_build != 'max':
        raise SystemExit('diag_oor categories assume max-built softmax windows')
    attn_weights = attn_weights.to(torch.bfloat16)
    attn_weights_max = torch.max(attn_weights, dim=dim, keepdim=True)[0]
    attn_weights = attn_weights - attn_weights_max
    del attn_weights_max

    mant, exp = torch.frexp(attn_weights)
    mant.mul_(16).round_()
    exp[attn_weights != 0] -= 1
    mant = mant.to(torch.int32)
    mant.abs_()
    exp[mant == 16] += 1

    max_exp_mask = exp > self.max_exp
    mant &= 0x7
    masked = attn_weights <= MASK_THRESHOLD
    exp[masked] = 0
    mode = STATE['mode']
    tagging = bool(mode) or STATE['stats']
    raw = exp.clone() if tagging else None

    exp, mant = self.window_softmax_approx(exp, mant)
    window_exp = exp + self.min_exp if tagging else None
    exponentials = self.lut[exp, mant]
    del mant, exp

    zero = attn_weights == 0
    exponentials[zero] = 1
    exponentials[max_exp_mask] = 0

    if tagging:
        cats = softmax_categories(self, raw, window_exp, max_exp_mask, masked, zero)
        del raw, window_exp
        if STATE['stats']:
            record_softmax(self.layer, cats, attn_weights, masked, dim)
        for cat, rule in mode.items():
            if cat not in cats:
                continue
            sel = cats[cat]
            if rule == 'exact':
                exponentials[sel] = torch.exp(attn_weights[sel].float()).to(exponentials.dtype)
            elif rule == 'one':
                exponentials[sel] = 1
            elif rule == 'edge':
                exponentials[sel] = self.lut[-1, -1]
            elif isinstance(rule, float):
                exponentials[sel] = rule
        del cats
    del zero

    exponentials[masked] = 0
    del max_exp_mask

    total = torch.sum(exponentials, dim=dim, keepdim=True)
    out = exponentials / total
    del total
    if STATE['stats'] and STATE['err'] is not None:
        record_softmax_error(self.layer, attn_weights, exponentials, masked, out, dim)
    del exponentials, masked
    return out


def silu_categories(self, x, exp, pos_exp, neg_exp):
    positive = x > 0
    negative = x < 0
    pos_in = positive & (exp >= self.pos_min_exp) & (exp <= self.max_pos_exp)
    neg_in = negative & (exp >= self.neg_min_exp) & (exp <= self.max_neg_exp)
    pos_window = pos_exp + self.pos_min_exp
    neg_window = neg_exp + self.neg_min_exp
    return {
        'ffn_pos_above': positive & (exp > self.max_pos_exp),
        'ffn_pos_below': positive & (exp < self.pos_min_exp),
        'ffn_neg_above': negative & (exp > self.max_neg_exp),
        'ffn_neg_below': negative & (exp < self.neg_min_exp),
        'ffn_below_slide': (pos_in & (pos_window > exp)) | (neg_in & (neg_window > exp)),
        'ffn_above_slide_in_lut': (pos_in & (pos_window < exp)) | (neg_in & (neg_window < exp)),
    }


def silu_nonlinear(self, x):
    x = x.to(torch.bfloat16)
    mant, exp = torch.frexp(x)
    mant = torch.round(mant * 16)
    exp = torch.where(torch.abs(mant) == 16, exp + 1, exp)
    exp = torch.where(x == 0, exp, exp - 1)
    mant = torch.abs(mant.to(torch.int32)) & 0x7
    exp = exp.to(torch.int32)
    mant = mant.to(torch.int32)

    pos_exp, pos_mant, neg_exp, neg_mant = self.window_silu_approx(exp, mant)
    pos_mant = pos_mant.to(torch.int32)
    neg_mant = neg_mant.to(torch.int32)
    silu = self.lut_index(x, pos_exp, pos_mant, neg_exp, neg_mant, exp)

    mode = STATE['mode']
    if mode or STATE['stats']:
        cats = silu_categories(self, x, exp, pos_exp, neg_exp)
        if STATE['stats']:
            record_silu(self.layer, cats, x)
        for cat, rule in mode.items():
            if cat not in cats:
                continue
            sel = cats[cat]
            if rule == 'exact':
                silu[sel] = torch.nn.functional.silu(x[sel].float()).to(silu.dtype)
            elif rule == 'half':
                silu[sel] = (x[sel].float() / 2).to(silu.dtype)
            elif rule == 'zero':
                silu[sel] = 0
        del cats
    return silu


def record_softmax(layer, cats, attn_weights, masked, dim):
    unmasked = int((~masked).sum().item())
    raw = torch.exp(attn_weights.float()).masked_fill(masked, 0.0)
    probs = raw / raw.sum(dim=dim, keepdim=True)
    rows = probs.numel() // probs.shape[dim]
    for cat, sel in cats.items():
        key = (layer, 'attention', cat)
        STATE['counts'][key][0] += int(sel.sum().item())
        STATE['counts'][key][1] += unmasked
        STATE['mass'][key] += float(probs[sel].sum().item())
        STATE['raw'][key] += float(raw[sel].sum().item())
        STATE['rows'][key] += rows
    del probs, raw


def err_bins(d, masked):
    edges = torch.tensor(ERR_EDGES, dtype=torch.float32, device=d.device)
    bins = torch.bucketize(d.float(), edges, right=True)
    bins = torch.where(d == 0, torch.full_like(bins, ERR_BINS - 1), bins)
    return torch.where(masked, torch.full_like(bins, ERR_BINS), bins)


def record_softmax_error(layer, d, e, masked, out, dim):
    if dim not in (-1, d.dim() - 1):
        raise SystemExit('record_softmax_error assumes softmax over the last dim')
    k = d.shape[-1]
    d2, e2, m2, o2 = (t.reshape(-1, k) for t in (d, e, masked, out))
    err = STATE['err'].setdefault(layer, torch.zeros(len(ERR_SUMS), ERR_BINS + 1, dtype=torch.float64,
                                                     device=d.device))
    row = STATE['row_err'].setdefault(layer, torch.zeros(len(ROW_SUMS), dtype=torch.float64, device=d.device))
    for start in range(0, d2.shape[0], ERR_CHUNK_ROWS):
        dc = d2[start:start + ERR_CHUNK_ROWS]
        mc = m2[start:start + ERR_CHUNK_ROWS]
        ec = e2[start:start + ERR_CHUNK_ROWS].double()
        oc = o2[start:start + ERR_CHUNK_ROWS].double()
        exact = torch.exp(dc.double()).masked_fill(mc, 0.0)
        probs = exact / exact.sum(dim=-1, keepdim=True)
        bins = err_bins(dc, mc).reshape(-1)
        diff = ec - exact
        rel = torch.where(exact > 0, diff / exact.clamp_min(1e-300), torch.zeros_like(diff))
        pdiff = oc - probs
        for i, v in enumerate((torch.ones_like(diff), diff, diff.abs(), rel, rel.abs(), exact, probs,
                               pdiff, pdiff.abs())):
            err[i] += torch.bincount(bins, weights=v.reshape(-1), minlength=ERR_BINS + 1)
        top = torch.argmax(dc, dim=-1, keepdim=True)
        top_exact = probs.gather(-1, top)
        top_err = oc.gather(-1, top) - top_exact
        row[0] += dc.shape[0]
        row[1] += top_exact.sum()
        row[2] += top_err.sum()
        row[3] += top_err.abs().sum()
        row[4] += pdiff.abs().sum()


def error_rows(exp_dim, mode, sm_anchor):
    lows = (float('-inf'),) + ERR_EDGES + (0.0,)
    highs = ERR_EDGES + (0.0, 0.0)
    err_rows, row_rows = [], []
    for layer in sorted(STATE['err']):
        err = STATE['err'][layer].cpu()
        row = STATE['row_err'][layer].cpu()
        n_rows = float(row[0])
        unmasked = float(err[0, :ERR_BINS].sum())
        for b in range(ERR_BINS):
            count = float(err[0, b])
            mean = (lambda i: float(err[i, b]) / count if count else '')
            err_rows.append({
                'exp_dim': exp_dim, 'mode': mode, 'sm_anchor': sm_anchor, 'layer': layer, 'bin': b,
                'x_lo': lows[b], 'x_hi': highs[b], 'count': int(count),
                'fraction_of_unmasked': count / unmasked if unmasked else '',
                'mean_err': mean(1), 'mean_abs_err': mean(2), 'mean_rel_err': mean(3),
                'mean_abs_rel_err': mean(4),
                'exact_mass_per_row': float(err[6, b]) / n_rows if n_rows else '',
                'prob_err_per_row': float(err[7, b]) / n_rows if n_rows else '',
                'abs_prob_err_per_row': float(err[8, b]) / n_rows if n_rows else ''})
        row_rows.append({
            'exp_dim': exp_dim, 'mode': mode, 'sm_anchor': sm_anchor, 'layer': layer, 'rows': int(n_rows),
            'mean_top_prob_exact': float(row[1]) / n_rows if n_rows else '',
            'mean_top_prob_err': float(row[2]) / n_rows if n_rows else '',
            'mean_abs_top_prob_err': float(row[3]) / n_rows if n_rows else '',
            'mean_row_l1': float(row[4]) / n_rows if n_rows else ''})
    return err_rows, row_rows


def record_silu(layer, cats, x):
    total = x.numel()
    for cat, sel in cats.items():
        key = (layer, 'ffn', cat)
        STATE['counts'][key][0] += int(sel.sum().item())
        STATE['counts'][key][1] += total


def install():
    from custom_nonlinear.custom_nonlinear_functions.vlp_silu_approx import VLPSilu
    from custom_nonlinear.custom_nonlinear_functions.vlp_softmax_approx import VLPSoftmax
    originals = {'softmax': VLPSoftmax.nonlinear, 'silu': VLPSilu.nonlinear}
    VLPSoftmax.nonlinear = softmax_nonlinear
    VLPSilu.nonlinear = silu_nonlinear
    return VLPSoftmax, VLPSilu, originals


def self_check():
    from profiling_api.windows import FfnWindow, SoftmaxWindow
    VLPSoftmax, VLPSilu, originals = install()
    common = dict(layer=0, device='cpu', profile_dims=[0], keys=[], profile_path=tempfile.mkdtemp() + '/')
    torch.manual_seed(0)
    q = 256
    scores = torch.randn(1, 2, q, q) * 6.0 - 10.0
    near = (torch.arange(q) % 4 == 0).view(1, 1, q)
    scores[..., 0] = 0.0
    scores[..., 1] = torch.where(near, torch.tensor(-0.02), torch.tensor(-20.0))
    scores[..., 2] = torch.where(near, torch.tensor(-0.003), torch.tensor(-20.0))
    scores = scores.clamp(max=0.0).to(torch.float16)
    mask = torch.triu(torch.full((q, q), torch.finfo(torch.float16).min, dtype=torch.float16), 1)
    scores = scores + mask
    acts = torch.randn(4, 3, 11008) * 1.5
    acts[..., ::97] *= 40.0
    acts[..., 1::13] *= 0.004
    acts = acts.to(torch.bfloat16)
    failures = []
    for exp_dim, sm_anchor in ((10, 2), (6, 2), (10, 3)):
        sm = VLPSoftmax(**SoftmaxWindow(exp_dim=exp_dim, anchor=sm_anchor).to_kwargs(), **common)
        fn = VLPSilu(**FfnWindow(exp_dim=exp_dim, pos_anchor=2, neg_anchor=2).to_kwargs(), **common)
        ref_sm = originals['softmax'](sm, scores.clone())
        ref_fn = originals['silu'](fn, acts.clone())
        future = torch.triu(torch.ones(q, q, dtype=torch.bool), 1).expand_as(ref_sm)
        for name, rules in MODES.items():
            STATE['mode'] = rules
            out_sm = sm.nonlinear(scores.clone())
            out_fn = fn.nonlinear(acts.clone())
            if not torch.all(out_sm[future] == 0):
                failures.append(f'{exp_dim}/anchor {sm_anchor}/{name}: masked entries got weight')
            if not torch.isfinite(out_sm).all() or not torch.isfinite(out_fn).all():
                failures.append(f'{exp_dim}/anchor {sm_anchor}/{name}: non-finite output')
            if name == 'as_is':
                if not torch.equal(out_sm, ref_sm):
                    failures.append(f'{exp_dim}/anchor {sm_anchor}: softmax wrapper differs from the kernel')
                if not torch.equal(out_fn, ref_fn):
                    failures.append(f'{exp_dim}/anchor {sm_anchor}: SiLU wrapper differs from the kernel')
        STATE['mode'] = {}
        STATE['stats'] = True
        STATE['counts'] = defaultdict(lambda: [0, 0])
        STATE['mass'] = defaultdict(float)
        STATE['raw'] = defaultdict(float)
        STATE['rows'] = defaultdict(int)
        sm.nonlinear(scores.clone())
        fn.nonlinear(acts.clone())
        STATE['stats'] = False
        seen = {cat: c[0] for (_, _, cat), c in STATE['counts'].items()}
        for cat in ('sm_above_slide_in_lut', 'ffn_above_slide_in_lut'):
            if seen.get(cat, 0):
                failures.append(f'{exp_dim}/anchor {sm_anchor}: {cat} = {seen[cat]}, expected 0 for max-built windows')
        print(f'exp_dim {exp_dim} anchor {sm_anchor} category counts on synthetic tensors: {seen}')
        STATE['mode'] = MODES['exact_all']
        out_fn = fn.nonlinear(acts.clone())
        cats = silu_categories(fn, acts, *frexp_parts(fn, acts))
        oor = torch.zeros_like(acts, dtype=torch.bool)
        for cat in FFN_CATS:
            oor |= cats[cat]
        exact = torch.nn.functional.silu(acts.float()).to(out_fn.dtype)
        if not torch.equal(out_fn[oor], exact[oor]):
            failures.append(f'{exp_dim}/anchor {sm_anchor}: exact_all SiLU differs from silu on out-of-range elements')
        STATE['mode'] = {}
    if failures:
        print('SELF-CHECK FAILED:\n  ' + '\n  '.join(failures))
        return 1
    print('self-check passed: as_is wrappers are bit-identical to the kernels; masked entries stay 0 '
          'in every mode; exact_all matches silu on out-of-range elements')
    return 0


def frexp_parts(fn, x):
    mant, exp = torch.frexp(x)
    mant = torch.round(mant * 16)
    exp = torch.where(torch.abs(mant) == 16, exp + 1, exp)
    exp = torch.where(x == 0, exp, exp - 1)
    mant = torch.abs(mant.to(torch.int32)) & 0x7
    exp = exp.to(torch.int32)
    pos_exp, _, neg_exp, _ = fn.window_silu_approx(exp, mant.to(torch.int32))
    return exp, pos_exp, neg_exp


def ppl_of(losses):
    total = 0.0
    for value in losses:
        total += value
    return math.exp(total / len(losses))


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument('--repo', default=REPO)
    p.add_argument('--n_samples', type=int, default=16)
    p.add_argument('--exp_dims', default='10,6')
    p.add_argument('--modes', default=','.join(MODES))
    p.add_argument('--out', default=None)
    p.add_argument('--stats_out', default=None)
    p.add_argument('--self_check', action='store_true')
    p.add_argument('--stats_modes', default='as_is')
    p.add_argument('--error_out', default=None)
    args = p.parse_args(argv)

    out = os.path.abspath(args.out) if args.out else None
    stats_out = os.path.abspath(args.stats_out) if args.stats_out else None
    error_out = os.path.abspath(args.error_out) if args.error_out else None
    os.chdir(args.repo)
    sys.path.insert(0, os.getcwd())
    if args.self_check:
        return self_check()
    if not (out and stats_out):
        raise SystemExit('--out and --stats_out are required for a GPU run')

    from profiling_api.evaluate import WindowEvalHarness
    from profiling_api.pipeline import ModelLoader
    from profiling_api.search import paired_ppl_ci
    from profiling_api.windows import FfnWindow, SoftmaxWindow
    from run_window_search import build_config, parse_args

    install()
    cfg = build_config(parse_args([
        '--model_config', 'config/model_config/llama/llama_2_7b.yaml',
        '--nonlinear_config', 'config/nonlinear_config/nonlinear_config.yaml',
        '--parameter_config', 'config/parameter_config/parameter_config.yaml',
        '--n_samples', str(args.n_samples)]))
    print('Loading model', flush=True)
    model = ModelLoader().load(cfg)
    model.model.eval()
    harness = WindowEvalHarness(model, seed_attention=SoftmaxWindow(exp_dim=10, anchor=2),
                                seed_ffn=FfnWindow(exp_dim=10, pos_anchor=2, neg_anchor=2))
    harness.setup(measure_baseline=True)
    print(f'baseline (unpatched) ppl {harness.baseline_ppl!r} over {args.n_samples} docs, '
          f'input_hash {harness.input_hash}', flush=True)

    modes = [m.strip() for m in args.modes.split(',') if m.strip()]
    unknown = [m for m in modes if m not in MODES]
    if unknown or modes[0] != 'as_is':
        raise SystemExit(f'--modes must start with as_is and use known modes; unknown {unknown}')
    stats_modes = {m.strip() for m in args.stats_modes.split(',') if m.strip()}
    if not stats_modes <= set(modes):
        raise SystemExit(f'--stats_modes {sorted(stats_modes - set(modes))} are not in --modes')

    os.makedirs(os.path.dirname(out), exist_ok=True)
    os.makedirs(os.path.dirname(stats_out), exist_ok=True)
    print('Looping through configurations', flush=True)
    stat_rows, err_rows, row_rows = [], [], []
    with open(out, 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerow({'exp_dim': '', 'mode': 'unpatched', 'ppl': harness.baseline_ppl,
                         'num_batches': harness.baseline_result.num_batches,
                         'n_tokens': harness.n_tokens, 'input_hash': harness.input_hash,
                         'wall_s': round(harness.baseline_result.wall_s, 2),
                         'batch_losses': ' '.join(repr(v) for v in harness.baseline_result.batch_losses)})
        for exp_dim in [int(d) for d in args.exp_dims.split(',')]:
            ffn = FfnWindow(exp_dim=exp_dim, pos_anchor=2, neg_anchor=2)
            reference = None
            for mode in modes:
                sm_anchor = SM_ANCHOR.get(mode, DEFAULT_SM_ANCHOR)
                assignment = harness.uniform(SoftmaxWindow(exp_dim=exp_dim, anchor=sm_anchor), ffn)
                STATE['mode'] = MODES[mode]
                STATE['stats'] = mode in stats_modes
                if STATE['stats']:
                    STATE['counts'] = defaultdict(lambda: [0, 0])
                    STATE['mass'] = defaultdict(float)
                    STATE['raw'] = defaultdict(float)
                    STATE['rows'] = defaultdict(int)
                    STATE['err'] = {} if error_out else None
                    STATE['row_err'] = {} if error_out else None
                result = harness.evaluate(assignment)
                STATE['mode'] = {}
                losses = list(result.batch_losses)
                row = {'exp_dim': exp_dim, 'sm_anchor': sm_anchor, 'mode': mode, 'ppl': result.ppl,
                       'num_batches': result.num_batches, 'n_tokens': result.n_tokens,
                       'input_hash': result.input_hash, 'wall_s': round(result.wall_s, 2),
                       'batch_losses': ' '.join(repr(v) for v in losses)}
                if mode == 'as_is':
                    reference = losses
                    if exp_dim == 10 and len(losses) >= 4:
                        first8 = ppl_of(losses[:4])
                        print(f'reproduction check: exp(mean of first 4 batch losses) = {first8!r}, '
                              f'committed 8-doc seed = {SEED_PPL_8DOC!r}, '
                              f'delta {first8 - SEED_PPL_8DOC:.3g}', flush=True)
                        if abs(first8 - SEED_PPL_8DOC) > 1e-9:
                            writer.writerow(row)
                            raise SystemExit('reproduction check FAILED: the as_is wrapper or the '
                                             'documents differ from the committed seed run; no other '
                                             'number from this job can be trusted')
                else:
                    ci = paired_ppl_ci(reference, losses)
                    row['gain_vs_as_is'] = ppl_of(reference) - result.ppl
                    if ci is not None:
                        row['paired_ci_low'], row['paired_ci_high'] = ci
                if STATE['stats']:
                    for (layer, site, cat), (count, n) in sorted(STATE['counts'].items()):
                        key = (layer, site, cat)
                        stat_rows.append({
                            'exp_dim': exp_dim, 'mode': mode, 'sm_anchor': sm_anchor,
                            'layer': layer, 'site': site, 'category': cat,
                            'count': count, 'n_unmasked': n, 'fraction': count / n if n else '',
                            'exact_mass_per_row': (STATE['mass'][key] / STATE['rows'][key]
                                                   if STATE['rows'].get(key) else ''),
                            'exact_mean_value': (STATE['raw'][key] / count
                                                 if site == 'attention' and count else '')})
                    if STATE['err'] is not None:
                        e_rows, r_rows = error_rows(exp_dim, mode, sm_anchor)
                        err_rows += e_rows
                        row_rows += r_rows
                    STATE['stats'] = False
                    STATE['err'] = STATE['row_err'] = None
                writer.writerow(row)
                f.flush()
                print({k: row.get(k, '') for k in FIELDS if k != 'batch_losses'}, flush=True)

    with open(stats_out, 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=STAT_FIELDS)
        writer.writeheader()
        writer.writerows(stat_rows)
    if error_out:
        os.makedirs(os.path.dirname(error_out), exist_ok=True)
        rows_out = os.path.splitext(error_out)[0] + '_rows.csv'
        for path, fields, rows in ((error_out, ERR_FIELDS, err_rows), (rows_out, ROW_FIELDS, row_rows)):
            with open(path, 'w', newline='') as f:
                writer = csv.DictWriter(f, fieldnames=fields)
                writer.writeheader()
                writer.writerows(rows)
        print(f'Saving error tables to {error_out} and {rows_out}', flush=True)
    print(f'Saving results to {out} and {stats_out}', flush=True)
    return 0


if __name__ == '__main__':
    sys.exit(main())
