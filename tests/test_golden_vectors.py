import json
import math
import os
import sys
from collections import defaultdict

import pytest
import torch

pytest.importorskip("transformers")

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for sub in (os.path.join('deliverables', 'golden_vectors'), os.path.join('original_pipeline', 'diag')):
    path = os.path.join(REPO, sub)
    if path not in sys.path:
        sys.path.insert(0, path)

import diag_oor
import make_golden_vectors
import near_zero_error
import vector_io
from kernel_trace import make_kernels, silu_trace, softmax_trace

NEG_MASK = torch.finfo(torch.float16).min


def causal_tile(seed=0, rows=256, keys=512, scale=4.0):
    g = torch.Generator().manual_seed(seed)
    x = (torch.randn(rows, keys, generator=g) * scale).to(torch.float16)
    q = torch.arange(rows).view(-1, 1) + (keys - rows)
    k = torch.arange(keys).view(1, -1)
    x[(k > q).expand(rows, keys)] = NEG_MASK
    x[0, -1] = float('-inf')
    return x


def activations(seed=0, tokens=4, width=11008):
    g = torch.Generator().manual_seed(seed)
    a = torch.randn(tokens, width, generator=g) * 1.5
    a[:, ::97] *= 40.0
    a[:, 1::13] *= 0.004
    a[:, 5::211] = 0.0
    return a.to(torch.float16)


class TestTraceMatchesKernel:
    @pytest.mark.parametrize("anchor", [2, 3])
    def test_softmax_trace_is_bit_identical(self, anchor):
        sm, _, _, _ = make_kernels(sm_anchor=anchor)
        x = causal_tile()
        tr = softmax_trace(sm, x)
        assert torch.equal(tr['out'], sm.nonlinear(x.clone()))
        assert torch.equal(tr['out'], sm.nonlinear(tr['x'].clone()))

    def test_softmax_stages_are_consistent(self):
        sm, _, _, _ = make_kernels()
        tr = softmax_trace(sm, causal_tile())
        plain = tr['flags'] == 0
        assert torch.equal(tr['exp_out'][plain], sm.lut[tr['lut_row'], tr['lut_col']][plain])
        assert torch.all(tr['exp_out'][(tr['flags'] & 1) > 0] == 1)
        assert torch.all(tr['exp_out'][(tr['flags'] & 6) > 0] == 0)
        assert torch.all(tr['lut_row'] < sm.exp_dim) and torch.all(tr['lut_col'] < 8)

    def test_silu_trace_is_bit_identical(self):
        _, fn, _, _ = make_kernels()
        x = activations()
        tr = silu_trace(fn, x)
        assert torch.equal(tr['out'], fn.nonlinear(x.clone()))


class TestVectorFiles:
    @pytest.mark.parametrize("kind,values", [
        ('bf16', torch.tensor([[0.0, -1.5, 3.25e-3], [float('-inf'), -65536.0, 7.0]]).to(torch.bfloat16)),
        ('int16', torch.tensor([[-134, 0, 15]], dtype=torch.int32)),
        ('int8', torch.tensor([-128, 0, 127], dtype=torch.int32)),
        ('uint8', torch.tensor([0, 7, 255], dtype=torch.int32)),
    ])
    def test_bin_and_hex_round_trip(self, kind, values, tmp_path):
        entry = vector_io.write_tensor(str(tmp_path), 't', values, kind)
        back = vector_io.read_tensor(str(tmp_path), entry)
        if kind == 'bf16':
            assert torch.equal(back.view(torch.int16), values.view(torch.int16))
        else:
            assert torch.equal(back.to(torch.int64), values.to(torch.int64))
        expected = vector_io.to_numpy(values, kind).astype(vector_io.KINDS[kind][0])
        assert (vector_io.read_hex(str(tmp_path), entry) == expected).all()

    def test_out_of_range_int8_is_refused(self, tmp_path):
        with pytest.raises(ValueError):
            vector_io.write_tensor(str(tmp_path), 't', torch.tensor([200]), 'int8')

    def test_synthetic_vectors_reproduce_through_the_kernel(self, tmp_path):
        make_golden_vectors.main(['--synthetic', '--out', str(tmp_path), '--no_hex'])
        meta = json.loads((tmp_path / 'meta.json').read_text())
        sm, fn, _, _ = make_kernels()
        sm_files = meta['softmax']['files']
        x = vector_io.read_tensor(str(tmp_path / 'softmax'), sm_files['x'])
        out = vector_io.read_tensor(str(tmp_path / 'softmax'), sm_files['out'])
        lut = vector_io.read_tensor(str(tmp_path / 'softmax'), sm_files['lut'])
        assert torch.equal(sm.nonlinear(x), out)
        assert torch.equal(lut, sm.lut)
        fn_files = meta['silu']['files']
        a = vector_io.read_tensor(str(tmp_path / 'silu'), fn_files['x'])
        b = vector_io.read_tensor(str(tmp_path / 'silu'), fn_files['out'])
        assert torch.equal(fn.nonlinear(a), b)
        assert meta['softmax']['check']['kernel_output_bit_identical']


class TestNearZeroSweep:
    def test_clamp_values_and_shared_band(self):
        rows = near_zero_error.sweep()
        x = rows['x']
        probe = int(torch.argmin((x + 0.001).abs()))
        a2 = float(rows['anchor2'][probe])
        a3 = float(rows['anchor3'][probe])
        assert a2 == float(torch.tensor(math.exp(-2.0 ** -5)).to(torch.bfloat16))
        assert a3 == float(torch.tensor(math.exp(-2.0 ** -4)).to(torch.bfloat16))
        band = (x <= -2.0 ** -4) & (x >= -7.5)
        assert torch.equal(rows['anchor2'][band], rows['anchor3'][band])
        assert torch.all(rows['anchor2'][x < -8.0] == 0)
        assert torch.all(rows['anchor3'][(x < -8.0) & (x > -15.0)] > 0)


class TestDiagErrorHook:
    def test_hook_leaves_output_unchanged_and_counts_every_entry(self):
        sm, _, _, _ = make_kernels()
        x = causal_tile().view(1, 1, 256, 512)
        reference = sm.nonlinear(x.clone())
        saved = dict(diag_oor.STATE)
        try:
            diag_oor.STATE.update(mode={}, stats=True, counts=defaultdict(lambda: [0, 0]),
                                  mass=defaultdict(float), raw=defaultdict(float), rows=defaultdict(int),
                                  err={}, row_err={})
            out = diag_oor.softmax_nonlinear(sm, x.clone())
            err_rows, row_rows = diag_oor.error_rows(10, 'as_is', 2)
        finally:
            diag_oor.STATE.clear()
            diag_oor.STATE.update(saved)
        assert torch.equal(out, reference)
        unmasked = int((x.to(torch.bfloat16) - x.to(torch.bfloat16).amax(-1, keepdim=True) > -65500).sum())
        assert sum(r['count'] for r in err_rows) == unmasked
        top = [r for r in err_rows if r['bin'] == diag_oor.ERR_BINS - 1][0]
        assert top['count'] >= 256
        assert row_rows[0]['rows'] == 256
        assert abs(sum(r['exact_mass_per_row'] for r in err_rows) - 1.0) < 1e-6
