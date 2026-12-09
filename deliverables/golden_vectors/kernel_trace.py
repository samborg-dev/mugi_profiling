import tempfile

import torch

from custom_nonlinear.custom_nonlinear_functions.vlp_silu_approx import VLPSilu
from custom_nonlinear.custom_nonlinear_functions.vlp_softmax_approx import VLPSoftmax
from profiling_api.windows import FfnWindow, SoftmaxWindow

MASK_THRESHOLD = -65500.0

SM_FLAG_ZERO = 1
SM_FLAG_ABOVE_LUT = 2
SM_FLAG_MASKED = 4

SILU_FLAG_ZERO = 1
SILU_FLAG_POS_ABOVE = 2
SILU_FLAG_POS_BELOW = 4
SILU_FLAG_NEG_ABOVE = 8
SILU_FLAG_NEG_BELOW = 16
SILU_FLAG_NEGATIVE = 32


def make_kernels(exp_dim=10, sm_anchor=2, ffn_anchor=2, group_size=256):
    common = dict(layer=0, device='cpu', profile_dims=[0], keys=[], profile_path=tempfile.mkdtemp() + '/')
    sm_window = SoftmaxWindow(exp_dim=exp_dim, anchor=sm_anchor, group_size=group_size)
    ffn_window = FfnWindow(exp_dim=exp_dim, pos_anchor=ffn_anchor, neg_anchor=ffn_anchor, group_size=group_size)
    sm = VLPSoftmax(**sm_window.to_kwargs(), **common)
    fn = VLPSilu(**ffn_window.to_kwargs(), **common)
    return sm, fn, sm_window, ffn_window


def softmax_trace(kernel, x):
    x = x.to(torch.bfloat16)
    row_max = torch.max(x, dim=-1, keepdim=True)[0]
    d = x - row_max

    mant, exp = torch.frexp(d)
    mant = mant.mul(16).round()
    exp[d != 0] -= 1
    mant = mant.to(torch.int32)
    mant = mant.abs()
    exp[mant == 16] += 1

    above = exp > kernel.max_exp
    mant = mant & 0x7
    masked = d <= MASK_THRESHOLD
    exp[masked] = 0
    raw_exp = exp.clone()
    raw_mant = mant.clone()

    lut_row, lut_col = kernel.window_softmax_approx(exp, mant)
    e = kernel.lut[lut_row, lut_col]
    zero = d == 0
    e[zero] = 1
    e[above] = 0
    e[masked] = 0

    row_sum = torch.sum(e, dim=-1, keepdim=True)
    out = e / row_sum

    flags = (zero.to(torch.uint8) * SM_FLAG_ZERO
             + (above & ~masked).to(torch.uint8) * SM_FLAG_ABOVE_LUT
             + masked.to(torch.uint8) * SM_FLAG_MASKED)
    return {
        'x': x,
        'row_max': row_max,
        'x_minus_max': d,
        'raw_exp': raw_exp,
        'raw_mant': raw_mant,
        'lut_row': lut_row,
        'lut_col': lut_col,
        'flags': flags,
        'exp_out': e,
        'row_sum': row_sum,
        'out': out,
    }


def silu_trace(kernel, x):
    x = x.to(torch.bfloat16)
    mant, exp = torch.frexp(x)
    mant = torch.round(mant * 16)
    exp = torch.where(torch.abs(mant) == 16, exp + 1, exp)
    exp = torch.where(x == 0, exp, exp - 1)
    mant = torch.abs(mant.to(torch.int32)) & 0x7
    exp = exp.to(torch.int32)
    mant = mant.to(torch.int32)

    pos_exp, pos_mant, neg_exp, neg_mant = kernel.window_silu_approx(exp, mant)
    pos_mant = pos_mant.to(torch.int32)
    neg_mant = neg_mant.to(torch.int32)
    out = kernel.lut_index(x, pos_exp, pos_mant, neg_exp, neg_mant, exp)

    positive = x > 0
    negative = x < 0
    flags = ((x == 0).to(torch.uint8) * SILU_FLAG_ZERO
             + (positive & (exp > kernel.max_pos_exp)).to(torch.uint8) * SILU_FLAG_POS_ABOVE
             + (positive & (exp < kernel.pos_min_exp)).to(torch.uint8) * SILU_FLAG_POS_BELOW
             + (negative & (exp > kernel.max_neg_exp)).to(torch.uint8) * SILU_FLAG_NEG_ABOVE
             + (negative & (exp < kernel.neg_min_exp)).to(torch.uint8) * SILU_FLAG_NEG_BELOW
             + negative.to(torch.uint8) * SILU_FLAG_NEGATIVE)
    return {
        'x': x,
        'raw_exp': exp,
        'raw_mant': mant,
        'lut_row': torch.where(negative, neg_exp, pos_exp),
        'lut_col': torch.where(negative, neg_mant, pos_mant),
        'flags': flags,
        'out': out,
    }
