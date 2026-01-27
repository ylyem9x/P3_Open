CUDA_VISIBLE_DEVICES=0 python scripts/rsl_rl/train.py \
    --task P3-G1-29DOF-v0 \
    --experiment_name g1_CNN \
    --run_name finetune \
    --max_iterations 3000 \
    --num_envs 4096 \
    --resume \
    --load_run "2026-01-27_17-11-32_test" \
    --checkpoint "model_0.pt"