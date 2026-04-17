#!/bin/bash
#SBATCH --partition general
#SBATCH --time 0-23:00 # set time
#SBATCH --job-name=sft_full
#SBATCH --chdir=/home/gyeongwk/Kernel-Coder # working directory

#SBATCH --gres=gpu:A6000:8
#SBATCH --mem=512GB
#SBATCH --cpus-per-task=128 # cpus

#SBATCH --output=logs/%x-%j.out # output log
#SBATCH --error=logs/%x-%j.err # error log
#SBATCH --mail-type=ALL
#SBATCH --mail-user=j1mk1m.dummy@gmail.com

source ~/anaconda3/etc/profile.d/conda.sh

source ~/.bashrc
conda activate verl

PROJECT_DIR="/data/user_data/gyeongwk/11891"
DATA_DIR="${PROJECT_DIR}/data/kernel-only"
OUTPUT_DIR="${PROJECT_DIR}/out/kernel-coder_qwen2.5-coder-7b-instruct_kernel-only_sft-full"

bash scripts/11891/sft_full.sh "$DATA_DIR" "$OUTPUT_DIR"