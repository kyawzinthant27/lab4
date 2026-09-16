#!/bin/bash
#SBATCH --job-name=lab4
#SBATCH --partition=gpu4090
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH --time=00:15:00
#SBATCH --output=lab4_%j.out
#SBATCH --error=lab4_%j.err

cd "$HOME/deep_learning/src/lab4"

PYTHON="$PWD/.venv/bin/python"
export MPLBACKEND=Agg

echo "=== JOB INFORMATION ==="
echo "Job ID: $SLURM_JOB_ID"
echo "Node: $(hostname)"
echo "CPUs: $SLURM_CPUS_PER_TASK"

echo "=== PART I - QUESTION 1 ==="
"$PYTHON" part1_regression.py

echo "=== PART I - QUESTION 2 ==="
"$PYTHON" part1_learning_rates.py

echo "=== PART I - QUESTION 3 ==="
"$PYTHON" part1_prediction.py

echo "=== PART II - QUESTION 1 ==="
"$PYTHON" part2_classification.py

echo "=== PART II - QUESTION 2 ==="
"$PYTHON" part2_prediction.py

echo "=== PART III ==="
"$PYTHON" part3_minibatch.py

echo "=== LAB 4 FINISHED ==="
