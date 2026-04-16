#!/bin/bash

# SLURM SUBMIT SCRIPT for LeJEPA SRH foundation model pretraining
#SBATCH --cpus-per-task=16
#SBATCH --nodes=1
#SBATCH --gres=gpu:a100:1
#SBATCH --mem=100G
#SBATCH --time=0-72:00:00
#SBATCH --job-name=lejepa_srh
#SBATCH --output=slurm_%j.out

# ---- Configuration ----
# Option 1: Provide data_dir with structure: data_dir/patient_id/img.png
# Option 2: Provide a pre-built JSON via --train_json
#
# Example with data_dir (auto-generates JSON):
#   python train_lejepa.py --data_dir /path/to/srh_data --output_path /path/to/output
#
# Example with JSON:
#   python train_lejepa.py --train_json /path/to/train.json --output_path /path/to/output

DATA_DIR="/path/to/your/SRH/data"        # <-- CHANGE THIS
OUTPUT_DIR="/path/to/output/lejepa_srh"   # <-- CHANGE THIS

# ---- Run ----
python train_lejepa.py \
  --data_dir "${DATA_DIR}" \
  --output_path "${OUTPUT_DIR}" \
  --val_json '' \
  --test_json '' \
  --fold_json '' \
  --num_folds 1 \
  --pretrained_path '' \
  --use_pretrained 0 \
  --model_name 'resnet50' \
  --embedding_size 512 \
  --device 0 \
  --workers 16 \
  --batch_size 256 \
  --multicrop 8 \
  --warmup 10 \
  --lr 2e-3 \
  --lambd 0.05 \
  --num_epochs 100 \
  --save_interval 10 \
  --num_classes 10
