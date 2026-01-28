CUDA_VISIBLE_DEVICES=0 python scripts/rsl_rl/train.py \
    --task P3-G1-29DOF-v0 \
    --run_name finetune \
    --max_iterations 3000 \
    --num_envs 4096 \
    --resume \
    --load_run "P3_NoLSFT" \
    --checkpoint "model_14000.pt"