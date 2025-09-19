#!/bin/bash -l

#SBATCH --nodes=1 # Allocate *at least* 5 nodes to this job.
#SBATCH --ntasks=1 # Allocate *at most* 5 tasks for job steps in the job
#SBATCH --cpus-per-task=1 # Each task needs only one CPU
#SBATCH --mem=20G # This particular job won't need much memory
#SBATCH --time=5-00:01:00  # 1 day and 1 minute
#SBATCH --mail-user=misla048@ucr.edu
#SBATCH --mail-type=ALL
#SBATCH --job-name="BACK"
#SBATCH -p vcggpu # You could pick other partitions for other jobs
#SBATCH --wait-all-nodes=1  # Run once all resources are available
#SBATCH --output=output_%j-%N.txt # logging per job and per host in the current directory. Both stdout and stderr are logged.



conda activate seg


python main.py --data /home/eegrad/mdislam/BISQUE/RareSpot/run.yaml \
--weights /home/eegrad/mdislam/BISQUE/RareSpot/checkpoint/RareSpotWeights.pt --img 512 --task test \
--name test --verbose --save-txt --batch-size 16 --n_epoch 4 --budget 0.125 \
--conf-thres 0.4 --n_aug 6 --freq 40 --threshold_memory_factor 2 --ema_flag 1 --aug_flag 1 --ema_momentum 0.999
