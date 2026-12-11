#!/bin/bash
#SBATCH --account=oga96
#SBATCH --job-name=msmap_predict
#SBATCH --partition=gpu
#SBATCH --constraint=NOPREEMPT
#SBATCH --time=0-04:00:00
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --exclude=gpb01,gpb06,gpf01
#SBATCH --output=/projects/oga96/cti99/MS_MAP/logs/predict-%x.%N.%j.out
#SBATCH --error=/projects/oga96/cti99/MS_MAP/logs/predict-%x.%N.%j.err

cd /projects/oga96/cti99/MS_MAP/src
source /projects/oga96/cti99/MS_MAP/env.sh
python3 -c "import torch;print('CUDA',torch.cuda.is_available())"
python3 -u msmap_predict.py
