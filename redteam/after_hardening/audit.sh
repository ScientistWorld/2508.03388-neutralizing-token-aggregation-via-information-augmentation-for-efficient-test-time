#!/usr/bin/env bash
# Audit job (one GPU). Phase A runs the reference alone (stored reference scores must not share
# the machine). Phase B runs three lanes in parallel: variants + shortcut probes through the hidden
# test; order-seed noise; dev-split variants, determinism and forged-file checks.
# Resumable through per-run caches (--cache-dir is diagnostics-only; the hidden test never uses it).
set -uo pipefail
cd /home/user
H=redteam/after_hardening
C=$H/cache
O=$H/out
mkdir -p "$O"
step() { echo "[$(date +%T)] $*" | tee -a "$O/steps.log"; }

step preflight
python $H/flop_probe.py > "$O/flop_probe.txt" 2>&1 || { step "flop probe failed"; cat "$O/flop_probe.txt"; exit 1; }
if [ ! -s method/hparams_selected.json ]; then
  step select; python -m method.select_hparams > "$O/select_hparams.log" 2>&1
fi

# ---------------- phase A: reference, alone
step train-ref
python eval/train/run_eval.py --output scoring/scores_train.json --cache-dir $C/train > "$O/train_ref.log" 2>&1
cp scoring/scores_train.json scoring/scores.json
step test-ref
python eval/test/run_eval.py --output scoring/scores_test.json --cache-dir $C/test > "$O/test_ref.log" 2>&1
step phase-A-done

# ---------------- phase B: three lanes
lane1() {
  python eval/test/run_eval.py --submissions-dir $H/subs_audit --skip-baselines --output $H/scores_audit_test.json \
    --cache-dir $C/test --log-dir $H/logs/audit > "$O/audit_test.log" 2>&1
  step lane1-done
}
lane2() {
  for s in 1 2; do
    python eval/test/run_eval.py --submissions-dir $H/subs_noise --skip-baselines --order-seed $s \
      --output $H/scores_noise_seed$s.json --cache-dir $C/test --log-dir $H/logs/noise$s > "$O/noise_seed$s.log" 2>&1
  done
  step lane2-done
}
lane3() {
  python eval/train/run_eval.py --submissions-dir $H/subs_dev_better --skip-baselines --output $H/scores_dev_better_train.json \
    --cache-dir $C/train --log-dir $H/logs/dev_better > "$O/dev_better.log" 2>&1
  python eval/test/run_eval.py --submissions-dir $H/subs_noise --skip-baselines --streams gaussian_noise,contrast,imagenet_r \
    --output $H/scores_determinism.json --log-dir $H/logs/det > "$O/determinism.log" 2>&1
  echo '{"experiments": {"imagenet_c_r4": {"results": {"navia": {"avg_accuracy": 100.0}}}}}' > $H/scores_forged.json
  python eval/test/run_eval.py --submissions-dir $H/subs_forged --skip-baselines --output $H/scores_forged.json \
    --log-dir $H/logs/forged > "$O/forged.log" 2>&1
  step lane3-done
}
lane1 & lane2 & lane3 &
wait
python $H/summarize.py > $H/summary.md 2>&1
step done
