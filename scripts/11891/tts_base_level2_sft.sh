python KernelCoder/test_time_scaling.py \
    --run_name test_time_scaling_base_Qwen3-8B_level2_sft_lora \
    --benchmark KernelBench \
    --level 2 \
    --method "base" \
    --num_parallel 1 \
    --num_iterations 1 \
    --server_type vllm \
    --vllm_host babel-t9-20 \
    --vllm_port 8084 \
    --model_name hosted_vllm//data/user_data/gyeongwk/11891/out/kernel-coder_qwen3-8b-lora/global_step_140/hf \
    --max_tokens 16384 \
    --temperature 0.7 \
    --hardware A6000_babel \
    --num_eval_devices 4 \
    --num_cpu_workers 16

