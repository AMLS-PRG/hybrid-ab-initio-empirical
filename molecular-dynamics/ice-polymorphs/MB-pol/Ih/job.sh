#!/bin/bash
#SBATCH --job-name=min      # create a short name for your job
#SBATCH --account=cicn2
#SBATCH --qos=acc_debug
#SBATCH --nodes=1                # node count
#SBATCH --ntasks-per-node=1      # number of tasks per node
#SBATCH --cpus-per-task=20       # cpu-cores per task (>1 if multi-threaded tasks)
#SBATCH --time=01:00:00          # total run time limit (HH:MM:SS)
#SBATCH --gres=gpu:1

pwd; hostname; date

module purge
module load miniforge
source activate /gpfs/projects/cicn2/dpjax-env
export SLURM_CPU_BIND=none
export PYTHON=/gpfs/projects/cicn2/dpjax-env/bin/python

$PYTHON script.py > log.txt

date
