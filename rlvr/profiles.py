"""Build default GRPO and DAPO trainer configuration."""

import copy

_SHARED_FIELDS = {
    "beta": 0.0,
    "chat_template_kwargs": {"enable_thinking": False},
    "gradient_accumulation_steps": 4,
    "gradient_checkpointing": True,
    "importance_sampling_level": "token",
    "learning_rate": 2e-05,
    "logging_steps": 1,
    "max_completion_length": 128,
    "max_steps": 60,
    "num_generations": 8,
    "num_iterations": 2,
    "optim": "adamw_torch",
    "per_device_train_batch_size": 8,
    "remove_unused_columns": False,
    "report_to": "none",
    "scale_rewards": "group",
    "temperature": 0.8,
    "top_k": 0,
    "top_p": 1.0,
    "use_vllm": False,
}

def build_profile(name: str, out_dir: str, seed: int = 22) -> dict:
    if name not in ("grpo", "dapo"):
        raise ValueError("name must be 'grpo' or 'dapo'")
    if not (isinstance(out_dir, str) and out_dir.strip()):
        raise ValueError("out_dir must be a non-empty str")
    if type(seed) is not int or seed < 0:
        raise ValueError("seed must be a non-negative int")
    d = copy.deepcopy(_SHARED_FIELDS)
    d["output_dir"] = out_dir
    d["seed"] = seed
    d["fp16"] = False
    d["bf16"] = False
    if name == "grpo":
        d["loss_type"] = "grpo"
        d["epsilon"] = 0.2
        d["epsilon_high"] = 0.2
        d["mask_truncated_completions"] = False
    else:
        d["loss_type"] = "dapo"
        d["epsilon"] = 0.2
        d["epsilon_high"] = 0.28
        d["mask_truncated_completions"] = True
    return d

def reward_setup(name: str) -> tuple[list[str], list[float]]:
    if name not in ("grpo", "dapo"):
        raise ValueError("name must be 'grpo' or 'dapo'")
    if name == "grpo":
        callbacks = ["correctness_reward", "format_reward"]
    else:
        callbacks = ["correctness_reward", "format_reward", "overlong_penalty"]
    return callbacks, [1.0] * len(callbacks)

# → skipped: DRY field loading, dynamic rewards module inspection; add when fields or callback order change.
