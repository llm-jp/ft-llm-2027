# Quick-start run on the sample data (llm-jp/ft-llm-2027-sft-sample, 100 mini-swe-agent trajectories, up to ~45K tokens)
# for llm-jp-4.1-8b-thinking-interleaved-sft on 1 node (8 GPUs): 2 epochs = a few dozen steps, a checkpoint every 10 steps.
MODEL_PARAMS=()

MODEL_PARAMS+=(
  model="llmjp4-8b"
  model.tensor_model_parallel_size=4
  model.pipeline_model_parallel_size=2
  model.max_seq_length=32768          # trajectories are long (p50 8K, p90 25K tokens); longer ones are dropped (logged)
  mbs=1
  gbs=4
  lr=0.00001
  min_lr=0.000001
  model.optim.sched.warmup_steps=2
  model.optim.sched.constant_steps=0
  trainer.sft.max_epochs=2
  trainer.sft.val_check_interval=10
)
