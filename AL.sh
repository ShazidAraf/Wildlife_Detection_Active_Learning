# CUDA_VISIBLE_DEVICES=5

python main.py --data /home/eegrad/mdislam/BISQUE/RareSpot/run.yaml \
--weights /home/eegrad/mdislam/BISQUE/RareSpot/checkpoint/RareSpotWeights.pt --img 512 --task test \
--name test --verbose --save-txt --batch-size 16 --n_epoch 4 --budget 0.125 \
--conf-thres 0.4 --n_aug 6 --freq 40 --threshold_memory_factor 2 --ema_flag 1 --aug_flag 1 --ema_momentum 0.999