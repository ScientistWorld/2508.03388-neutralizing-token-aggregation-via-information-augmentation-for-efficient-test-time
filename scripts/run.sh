#!/usr/bin/env bash
# Job entry point: reproduce the reference end to end (see scripts/reproduce.sh).
# The hardening audit that verified the gym is redteam/after_hardening/audit.sh.
set -euo pipefail
cd /home/user
bash scripts/reproduce.sh
