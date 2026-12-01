#!/usr/bin/env bash
set -euo pipefail

cd /home/user

bash scripts/reproduce.sh
bash scripts/evaluate_train.sh
bash scripts/evaluate_test.sh

python - <<'PY'
import json
from pathlib import Path

train_path = Path("scoring/scores_train.json")
test_path = Path("scoring/scores_test.json")
for path in (train_path, test_path):
    if not path.exists():
        raise SystemExit(f"missing expected score file: {path}")
    json.load(path.open("r", encoding="utf-8"))

train = json.load(train_path.open("r", encoding="utf-8"))
test = json.load(test_path.open("r", encoding="utf-8"))
if set(train["experiments"]) != set(test["experiments"]):
    raise SystemExit("train/test experiment sets differ")
for exp_name in sorted(train["experiments"]):
    train_methods = set(train["experiments"][exp_name]["results"])
    test_methods = set(test["experiments"][exp_name]["results"])
    if train_methods != test_methods:
        raise SystemExit(f"train/test method sets differ for {exp_name}")
PY
