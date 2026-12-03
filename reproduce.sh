#!/usr/bin/env bash
# Runs the test suite and the reduced-configuration experiments end to end.
set -uo pipefail

python -m pytest -q

python -m exp.exp1
python -m exp.exp2
python -m exp.exp3
python -m exp.exp4

echo "Done. See results/RESULTS.md for the comparison with the paper."
