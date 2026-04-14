#!/usr/bin/env bash
set -euo pipefail

echo "=== Running tests ==="
pytest tests/ -v

echo ""
echo "=== Experiment 1: Chain Gap Verification ==="
python experiments/exp1_chain_gap.py

echo ""
echo "=== Experiment 2: Gridworld AC-DVH ==="
python experiments/exp2_gridworld_acdvh.py

echo ""
echo "=== Experiment 3: Horizon Scaling ==="
python experiments/exp3_horizon_scaling.py

echo ""
echo "=== Experiment 4: Environment Distribution Sweep ==="
echo "(This takes ~4 hours. Pass --max-env-seed 3 for a quick ~1 hour run.)"
python experiments/exp4_env_distribution.py

echo ""
echo "=== All experiments completed successfully ==="
