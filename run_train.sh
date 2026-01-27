CUDA_VISIBLE_DEVICES=0 python scripts/rsl_rl/train.py \
--task P3-G1-29DOF-v0 \
--experiment_name g1_LSP_Termin10 \
--run_name test \
--max_iterations 15000 \
--num_envs 4096