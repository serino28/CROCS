#!/usr/bin/env bash
# Virtual environment with the pinned packages, and Arditi et al.'s code at the commit used in the paper.
#   bash setup.sh            # creates .venv in this folder
#   source .venv/bin/activate
set -euo pipefail
cd "$(dirname "$0")"
PY=${PYTHON:-python3}
"$PY" -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
if [ ! -d third_party/refusal_direction/.git ]; then
  git clone https://github.com/andyrdt/refusal_direction.git third_party/refusal_direction
fi
git -C third_party/refusal_direction checkout --quiet 9d852fa
echo "ok: source .venv/bin/activate, then python prefetch.py --models <tags>"
