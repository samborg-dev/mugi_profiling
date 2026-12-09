#!/bin/bash

#SBATCH --account=bebv-delta-gpu
#SBATCH --time=00:45:00
#SBATCH --cpus-per-task=1
#SBATCH --ntasks=16
#SBATCH --partition=gpuH200x8
#SBATCH --gres=gpu:1
#SBATCH --mem=64g
#SBATCH --job-name=near_zero_capture

set -u
source "$HOME/mugi_profiling/original_pipeline/env.sh"

REPO="$HOME/mugi_profiling"
OUT="$WORK/near_zero_${SLURM_JOB_ID:-local}"
mkdir -p "$OUT"
cd "$REPO"
git rev-parse HEAD > "$OUT/code_commit.txt"
git status --porcelain --untracked-files=all >> "$OUT/code_commit.txt"

step() {
    local name="$1" rc="$2"
    echo "$name rc=$rc" | tee -a "$OUT/steps.txt"
}

python -m pytest -q tests/test_golden_vectors.py tests/test_softmax_mask.py tests/test_reset_lut.py 2>&1 | tee "$OUT/pytest.log"
step pytest "${PIPESTATUS[0]}"

python -u "$ORIG/diag/diag_oor.py" --repo "$REPO" --self_check 2>&1 | tee "$OUT/self_check.log"
SELF_CHECK=${PIPESTATUS[0]}
step self_check "$SELF_CHECK"

python -u "$ORIG/diag/near_zero_error.py" --out "$OUT/near_zero_error.csv" 2>&1 | tee "$OUT/near_zero_error.log"
step sweep "${PIPESTATUS[0]}"

python -u deliverables/golden_vectors/make_golden_vectors.py --synthetic --out "$OUT/golden_vectors_synthetic" 2>&1 | tee "$OUT/vectors_synthetic.log"
step vectors_synthetic "${PIPESTATUS[0]}"

python -u deliverables/golden_vectors/capture_llama.py --out "$OUT/capture_layer5.pt" 2>&1 | tee "$OUT/capture.log"
CAPTURE=${PIPESTATUS[0]}
step capture "$CAPTURE"
if [ "$CAPTURE" -eq 0 ]; then
    python -u deliverables/golden_vectors/make_golden_vectors.py --capture "$OUT/capture_layer5.pt" --out "$OUT/golden_vectors_llama" 2>&1 | tee "$OUT/vectors_llama.log"
    step vectors_llama "${PIPESTATUS[0]}"
fi

if [ "$SELF_CHECK" -eq 0 ]; then
    run_unit diag near_zero python -u "$ORIG/diag/diag_oor.py" \
        --repo "$REPO" \
        --n_samples 16 --exp_dims 10 \
        --modes as_is,shift_anchor3 --stats_modes as_is,shift_anchor3 \
        --out "$OUT/near_zero_ppl.csv" --stats_out "$OUT/near_zero_stats.csv" \
        --error_out "$OUT/near_zero_real_error.csv"
    step diag "$?"
else
    step diag skipped_self_check_failed
fi

du -sh "$OUT"/* | tee -a "$OUT/steps.txt"
echo "outputs in $OUT"
