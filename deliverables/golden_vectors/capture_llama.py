import argparse
import os
import sys

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument('--out', required=True)
    p.add_argument('--layer', type=int, default=5)
    p.add_argument('--head', type=int, default=0)
    p.add_argument('--softmax_rows', type=int, default=256)
    p.add_argument('--silu_tokens', type=int, default=64)
    p.add_argument('--gemm_tokens', type=int, default=64)
    p.add_argument('--gemm_out_channels', type=int, default=256)
    p.add_argument('--n_samples', type=int, default=2)
    args = p.parse_args(argv)

    out = os.path.abspath(args.out)
    os.chdir(REPO)
    sys.path.insert(0, REPO)

    from custom_nonlinear.custom_nonlinear_functions.vlp_silu_approx import VLPSilu
    from custom_nonlinear.custom_nonlinear_functions.vlp_softmax_approx import VLPSoftmax
    from profiling_api.evaluate import WindowEvalHarness
    from profiling_api.pipeline import ModelLoader
    from profiling_api.windows import FfnWindow, SoftmaxWindow
    from run_window_search import build_config, parse_args

    attention = SoftmaxWindow(exp_dim=10, anchor=2)
    ffn = FfnWindow(exp_dim=10, pos_anchor=2, neg_anchor=2)
    cfg = build_config(parse_args([
        '--model_config', 'config/model_config/llama/llama_2_7b.yaml',
        '--nonlinear_config', 'config/nonlinear_config/nonlinear_config.yaml',
        '--parameter_config', 'config/parameter_config/parameter_config.yaml',
        '--n_samples', str(args.n_samples)]))
    print('Loading model', flush=True)
    host = ModelLoader().load(cfg)
    host.model.eval()
    harness = WindowEvalHarness(host, seed_attention=attention, seed_ffn=ffn)
    harness.setup(measure_baseline=False)

    captured = {}
    orig_softmax = VLPSoftmax.nonlinear
    orig_silu = VLPSilu.nonlinear

    def softmax_capture(self, attn_weights, dim=-1, dtype=torch.bfloat16):
        if self.layer == args.layer and 'softmax_in' not in captured:
            captured['softmax_in'] = attn_weights[0, args.head, -args.softmax_rows:, :].detach().cpu().clone()
            captured['softmax_full_shape'] = list(attn_weights.shape)
        return orig_softmax(self, attn_weights, dim=dim, dtype=dtype)

    def silu_capture(self, x):
        if self.layer == args.layer and 'silu_in' not in captured:
            captured['silu_in'] = x[0, -args.silu_tokens:, :].detach().cpu().clone()
            captured['silu_full_shape'] = list(x.shape)
        return orig_silu(self, x)

    def gemm_capture(module, inputs):
        if 'gemm_x' not in captured:
            captured['gemm_x'] = inputs[0][0, -args.gemm_tokens:, :].detach().cpu().clone()
            captured['gemm_w'] = module.weight[:args.gemm_out_channels, :].detach().cpu().clone()
            captured['gemm_full_shapes'] = {'x': list(inputs[0].shape), 'w': list(module.weight.shape)}

    VLPSoftmax.nonlinear = softmax_capture
    VLPSilu.nonlinear = silu_capture
    gate_proj = host.model.model.layers[args.layer].mlp.gate_proj
    handle = gate_proj.register_forward_pre_hook(gemm_capture)
    try:
        result = harness.evaluate(harness.uniform(attention, ffn))
    finally:
        handle.remove()
        VLPSoftmax.nonlinear = orig_softmax
        VLPSilu.nonlinear = orig_silu

    missing = [k for k in ('softmax_in', 'silu_in', 'gemm_x') if k not in captured]
    if missing:
        raise SystemExit(f'capture failed, nothing recorded for {missing}')

    seq = captured['softmax_full_shape'][-2]
    first_query = seq - captured['softmax_in'].shape[0]
    captured['meta'] = {
        'source': 'llama-2-7b forward pass',
        'model': host.model_name,
        'dataset': 'allenai/c4 en validation (first documents with >= 4096 tokens)',
        'document': 0,
        'layer': args.layer,
        'head': args.head,
        'softmax_query_rows': [first_query, seq - 1],
        'softmax_note': 'pre-softmax scores (Q K^T * scale + causal mask, fp16) for one head; '
                        'the tile is run through the kernel on its own, so its 256 rows form one window group',
        'silu_tokens': [captured['silu_full_shape'][1] - args.silu_tokens, captured['silu_full_shape'][1] - 1],
        'silu_note': 'gate_proj output, fp16, before act_fn',
        'gemm_note': 'gate_proj input (post-RMSNorm hidden states) and the first output channels of the fp16 '
                     'gate_proj weight; not quantized, no GEMM vectors are produced from these yet',
        'kernel_in_model': {'softmax': attention.to_kwargs(), 'silu': ffn.to_kwargs()},
        'input_hash': harness.input_hash,
        'ppl_this_run': result.ppl,
    }
    os.makedirs(os.path.dirname(out), exist_ok=True)
    torch.save(captured, out)
    print({k: (list(v.shape) if torch.is_tensor(v) else v) for k, v in captured.items() if k != 'meta'}, flush=True)
    print(f'ppl over {args.n_samples} docs with the current kernel: {result.ppl!r}', flush=True)
    print(f'Saved capture to {out}', flush=True)
    return 0


if __name__ == '__main__':
    sys.exit(main())
