CUDA_VISIBLE_DEVICES=0 python scripts/rsl_rl/play.py \
--task P3-G1-29DOF-Play-v0 \
--num_envs 32 \
--real-time \
--checkpoint logs/rsl_rl/g1_parkour/P3_LSFT/model_16000.pt \
--visualize_scan
