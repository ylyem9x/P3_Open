CUDA_VISIBLE_DEVICES=0 python scripts/rsl_rl/play.py \
--task P3-G1-29DOF-Play-v0 \
--num_envs 32 \
--real-time \
--checkpoint logs/rsl_rl/g1_CNN/2026-01-27_19-50-43_finetune/model_0.pt \
--visualize_scan
