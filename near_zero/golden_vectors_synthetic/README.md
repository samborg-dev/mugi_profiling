# Mugi golden vectors: softmax and SiLU

These are reference inputs and outputs from the Python Mugi simulation, for checking the RTL array. There is one large softmax op and one large SiLU op, from Llama-2-7B layer 5. Every intermediate stage is included, so a mismatch can be traced to the stage where it starts. (A fallback set built from synthetic inputs uses the same format; `source` in `meta.json` says which set you have.)

The outputs come from the simulation kernels themselves (`VLPSoftmax`, `VLPSilu` in `custom_nonlinear/custom_nonlinear_functions/`). They were not written separately: the generator checks that its stage-by-stage trace is bit-identical to the kernel output, and it refuses to write any files if it isn't.

## Layout

```
meta.json            shapes, kinds, kernel config, LUT ranges, source and code commit
softmax/<stage>.bin  raw little-endian, row-major
softmax/<stage>.hex  same data, one element per line (for $readmemh)
silu/<stage>.bin
silu/<stage>.hex
```

| kind | bytes | .hex digits | notes |
|---|---|---|---|
| bf16 | 2 | 4 | the uint16 bit pattern of the bf16 value |
| int16 | 2 | 4 | two's complement |
| uint8 | 1 | 2 | |

`meta.json` lists the shape of every file. C++ read example:

```cpp
std::vector<uint16_t> x(rows * cols);
std::ifstream("softmax/x.bin", std::ios::binary).read((char*)x.data(), x.size() * 2);
```

## Kernel configuration

| | value |
|---|---|
| LUT size | 10 rows × 8 columns (exp_dim 10, 3-bit mantissa) |
| Softmax LUT | `lut[r][m] = exp(-(1 + m/8) · 2^(min_exp + r))`, max_exp 2, min_exp -7 |
| SiLU LUTs | `pos_lut[r][m] = silu((1 + m/8) · 2^(pos_min_exp + r))`; `neg_lut` is the same with a negative argument; both have max exponent 2 and min exponent -7 |
| Slide width | 8 exponents (the array width) |
| Group | 256 elements share one slide (the array height) |

The exact LUT contents are included as `softmax/lut`, `silu/pos_lut` and `silu/neg_lut`.

## Softmax stages (`softmax/`, shape [256, 4096])

| stage | kind | meaning |
|---|---|---|
| `x` | bf16 | Input scores (QKᵀ·scale + causal mask) for 256 consecutive query rows of one head. Masked entries are -65536 (fp16 min rounded to bf16). |
| `row_max` | bf16 | Max of each row, shape [256, 1]. |
| `x_minus_max` | bf16 | `x - row_max`, computed in bf16. Always ≤ 0. |
| `raw_exp`, `raw_mant` | int16, uint8 | `x_minus_max` rounded to `-(1 + m/8) · 2^e` (see below). Masked entries have `raw_exp` 0. |
| `lut_row`, `lut_col` | uint8 | LUT address after the slide clamp. `lut_row = e - min_exp`. |
| `flags` | uint8 | bit0: `x == row_max` (exp forced to 1). bit1: `e > max_exp` (exp forced to 0). bit2: masked (exp forced to 0). |
| `exp_out` | bf16 | `lut[lut_row][lut_col]`, unless a flag overrides it. |
| `row_sum` | bf16 | Sum of `exp_out` over each row, shape [256, 1]. |
| `out` | bf16 | `exp_out / row_sum`. |

## SiLU stages (`silu/`, shape [64, 11008])

| stage | kind | meaning |
|---|---|---|
| `x` | bf16 | gate_proj output for 64 tokens, before the activation |
| `raw_exp`, `raw_mant` | int16, uint8 | `x` rounded to `±(1 + m/8) · 2^e` |
| `lut_row`, `lut_col` | uint8 | address in `pos_lut` if x > 0, in `neg_lut` if x < 0, after the slide clamp |
| `flags` | uint8 | bit0: x == 0 (out 0). bit1: positive with e above the LUT (out = x). bit2: positive with e below the LUT (out 0). bit3: negative with e above the LUT (out 0). bit4: negative with e below the LUT (out 0). bit5: x < 0. |
| `out` | bf16 | SiLU output |

## Behaviours to match (these are not bugs)

1. **Mantissa rounding is round-half-to-even, not truncation.**
   - The significand is rounded to 1 + 3 bits: `round(frac · 16)`, where `frac` is the frexp fraction in [0.5, 1).
   - If it rounds up to 16, the exponent goes up by one and m becomes 0.
   - For example, -7.9 rounds to -(1 + 0/8) · 2^3, which is above max_exp, so its exp is 0.
2. **The slide clamp.** Inside one group, the slide covers `[top - 7, top]`, where `top = min(largest exponent in the group, max_exp)`.
   - Exponents above the slide clamp to `top` with m = 7.
   - Exponents below it clamp to `top - 7` with m = 0.
   - Softmax inputs very close to the row max therefore get `exp(-2^(top-7))` (≈ 0.969 when top = 2), not ≈ 1. Only the row max itself is forced to exactly 1.
3. **Softmax groups run down a key column.**
   - Each group is 256 query rows of one key column.
   - In these files the tile is exactly 256 rows, so every column is one group.
   - In the full model, the simulation groups rows that are (B·H·Q)/256 apart. That matters if more than 256 rows are ever streamed through at once.
4. **SiLU groups are 256 consecutive elements along the 11008 dimension** (43 groups per token). Both the positive and the negative slide take `top` from the largest exponent in the group, whichever sign it has.
5. **Softmax normalization is a plain bf16 sum, then a bf16 divide.**
   - There is no reciprocal LUT. `row_sum` is PyTorch's bf16 sum, so its accumulation order follows PyTorch.
   - If the hardware accumulates in a different order or in wider precision, small `row_sum` differences are expected. Compare `exp_out` exactly first, then `out` within 1 bf16 ulp.

## Not included yet: GEMM

The simulation does not model the BF16 × INT4 GEMM numerically. The paper treats that GEMM as exact, and the architecture model only counts its cycles. GEMM vectors need the following settled first:
- INT4 group size
- scale and zero-point format
- accumulator width
- where the output is rounded to BF16

The capture file already holds the layer-5 `gate_proj` inputs and a weight slice, so GEMM vectors can be produced once the spec is set.
