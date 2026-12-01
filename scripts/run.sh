#!/usr/bin/env bash
# Red-team audit job (temporary; restored with git after the audit).
set -uo pipefail
cd /home/user
bash redteam/run_all.sh
