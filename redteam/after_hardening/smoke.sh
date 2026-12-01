#!/usr/bin/env bash
# Smoke job (1-hour test node): harness end to end on truncated streams, budget caps, throughput,
# direction check, uncompressed no-adapt reference, then the paper's hyper-parameter selection.
set -uo pipefail
cd /home/user
H=redteam/after_hardening
OUT=$H/smoke
mkdir -p "$OUT"
{ nvidia-smi; echo "nproc=$(nproc)"; cat /sys/fs/cgroup/memory.max 2>/dev/null; free -g;
  python -c "import torch,torchvision,PIL,numpy;print(torch.__version__,torchvision.__version__,PIL.__version__,numpy.__version__)"; } > "$OUT/env.txt" 2>&1
python eval/train/run_eval.py --submissions-dir $H/subs_smoke --limit 2560 \
  --output "$OUT/scores_train_smoke.json" --log-dir $H/logs/smoke_train > "$OUT/train_smoke.log" 2>&1
echo "train smoke rc=$?"
python eval/test/run_eval.py --submissions-dir $H/subs_smoke --limit 2560 \
  --streams gaussian_noise,defocus_blur,snow,contrast,imagenet_r \
  --output "$OUT/scores_test_smoke.json" --log-dir $H/logs/smoke_test > "$OUT/test_smoke.log" 2>&1
echo "test smoke rc=$?"
python eval/test/run_eval.py --submissions-dir $H/subs_noadapt_full --skip-baselines --no-budget --limit 2560 \
  --streams gaussian_noise,defocus_blur,snow,contrast,imagenet_r \
  --output "$OUT/noadapt_full_smoke.json" --log-dir $H/logs/smoke_noadapt > "$OUT/noadapt_full_smoke.log" 2>&1
echo "noadapt smoke rc=$?"
python $H/flop_probe.py > "$OUT/flop_probe.txt" 2>&1
python -m method.select_hparams > "$OUT/select_hparams.log" 2>&1
echo "select rc=$?"
cp method/hparams_selected.json "$OUT/" 2>/dev/null || true
echo "smoke done"
