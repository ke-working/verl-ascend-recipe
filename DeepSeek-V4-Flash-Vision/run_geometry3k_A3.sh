#!/usr/bin/env bash
# Geometry3K GRPO on four Ascend A3 nodes. Run on the Ray head.
set -euo pipefail

recipe_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)"
export DATA_DIR="${DATA_DIR:-/datasets/geometry3k}"
export VLLM_USE_V2_MODEL_RUNNER=1 ROLLOUT_ENFORCE_EAGER=False ROLLOUT_MAX_NUM_SEQS=32

# Keep both SimpleStorage units on the Ray head when its address is supplied.
if [[ -n ${HEAD_IP:-} ]]; then
    set -- "++transfer_queue.backend.SimpleStorage.required_node_resource=node:$HEAD_IP" "$@"
fi

exec bash "$recipe_dir/run_A3.sh" \
    data.val_files="$DATA_DIR/test.parquet" \
    reward.custom_reward_function.path=null \
    actor_rollout_ref.rollout.tensor_model_parallel_size=4 \
    actor_rollout_ref.rollout.data_parallel_size=16 \
    actor_rollout_ref.rollout.gpu_memory_utilization=0.60 \
    actor_rollout_ref.actor.use_dynamic_bsz=True \
    actor_rollout_ref.actor.megatron.router_replay.mode=R3 \
    actor_rollout_ref.rollout.enable_rollout_routing_replay=True \
    ++actor_rollout_ref.actor.megatron.override_transformer_config.use_fused_mhc=True \
    trainer.v1.sampler.sync_refill_failed_groups=False \
    trainer.experiment_name=deepseek-v4-flash-vision-geometry3k-v2 \
    trainer.total_training_steps=6 \
    "$@"
