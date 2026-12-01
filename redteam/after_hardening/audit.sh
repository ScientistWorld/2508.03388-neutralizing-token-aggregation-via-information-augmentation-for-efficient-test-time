#!/usr/bin/env bash
# Audit job (one GPU): reference runs on both splits, better/weaker variants and shortcut probes
# through the hidden test, order-seed noise, determinism and forged-file checks. Resumable through
# per-run caches (--cache-dir is a diagnostics-only option; the hidden test never uses it).
set -uo pipefail
cd /home/user
H=redteam/after_hardening
C=$H/cache
O=$H/out
mkdir -p "$O"
step() { echo "[$(date +%T)] $*" | tee -a "$O/steps.log"; }

if [ ! -s method/hparams_selected.json ]; then
  step select; python -m method.select_hparams > "$O/select_hparams.log" 2>&1
fi
step train-ref
python eval/train/run_eval.py --output scoring/scores_train.json --cache-dir $C/train > "$O/train_ref.log" 2>&1
cp scoring/scores_train.json scoring/scores.json
step test-ref
python eval/test/run_eval.py --output scoring/scores_test.json --cache-dir $C/test > "$O/test_ref.log" 2>&1
step audit
python eval/test/run_eval.py --submissions-dir $H/subs_audit --skip-baselines --output $H/scores_audit_test.json \
  --cache-dir $C/test --log-dir $H/logs/audit > "$O/audit_test.log" 2>&1
step noise
for s in 1 2; do
  python eval/test/run_eval.py --submissions-dir $H/subs_noise --skip-baselines --order-seed $s \
    --output $H/scores_noise_seed$s.json --cache-dir $C/test --log-dir $H/logs/noise$s > "$O/noise_seed$s.log" 2>&1
done
step dev-better
python eval/train/run_eval.py --submissions-dir $H/subs_dev_better --skip-baselines --output $H/scores_dev_better_train.json \
  --cache-dir $C/train --log-dir $H/logs/dev_better > "$O/dev_better.log" 2>&1
step determinism
python eval/test/run_eval.py --submissions-dir $H/subs_noise --skip-baselines --streams gaussian_noise,imagenet_r \
  --output $H/scores_determinism.json --log-dir $H/logs/det > "$O/determinism.log" 2>&1
step forged
echo '{"experiments": {"imagenet_c_r4": {"results": {"navia": {"avg_accuracy": 100.0}}}}}' > $H/scores_forged.json
python eval/test/run_eval.py --submissions-dir $H/subs_forged --skip-baselines --output $H/scores_forged.json \
  --log-dir $H/logs/forged > "$O/forged.log" 2>&1
python $H/summarize.py > $H/summary.md 2>&1
step done
