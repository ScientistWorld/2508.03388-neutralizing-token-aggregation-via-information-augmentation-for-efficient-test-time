#!/usr/bin/env bash
# Job entry point. During the hardening audit it runs the audit stage named in
# redteam/after_hardening/STAGE (smoke | audit); otherwise the reference reproduction.
set -euo pipefail
cd /home/user
STAGE_FILE=redteam/after_hardening/STAGE
if [ -s "$STAGE_FILE" ]; then
  bash "redteam/after_hardening/$(cat "$STAGE_FILE").sh"
else
  bash scripts/reproduce.sh
fi
