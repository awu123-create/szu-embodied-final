#!/usr/bin/env python3
"""Collect per-step OpenVLA/VLA-Cache diagnostics for one LIBERO-Spatial episode.

Run from the repository root, for example:

    envs/openvla/bin/python -s diagnose_cache.py \
        --task_id 0 --episode_idx 1 --use_vla_cache False
    envs/openvla/bin/python -s diagnose_cache.py \
        --task_id 0 --episode_idx 1 --use_vla_cache True

Both task_id and episode_idx are zero-based. Thus the example is task 1,
episode 2 in human-readable names. The two runs use the same initial state.

Each run creates diagnostics/<task>_<episode>_<mode>_<timestamp>/ containing:
    metadata.json       Run configuration, code metadata, and outcome
    steps.jsonl         One JSON object per active control step
    frames/*.png        Clean images without cache overlays
    overlays/*.png      VLA-Cache visualization images (cache runs only)

Patch IDs in steps.jsonl are zero-based indices in the 16x16 visual-token grid.
Selected reusable patches are candidates passed to the model; the JSONL also
records the configured token mask and layer-adaptive reuse schedule. The script
observes the original cache functions without changing their return values, and
does not write results/results.csv or modify the formal evaluator.
"""

import argparse
import inspect
import json
import os
import site
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SRC_OPENVLA = ROOT / "src" / "openvla"
DEFAULT_CHECKPOINT = SRC_OPENVLA / "checkpoints" / "openvla-7b-finetuned-libero-spatial"
DEFAULT_OUTPUT_ROOT = ROOT / "diagnostics"
VISION_TOKENS = 256


def parse_bool(value):
    if value == "True":
        return True
    if value == "False":
        return False
    raise argparse.ArgumentTypeError("expected True or False")


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task_id", type=int, required=True, help="Zero-based LIBERO task index")
    parser.add_argument("--episode_idx", type=int, required=True, help="Zero-based initial-state index")
    parser.add_argument("--use_vla_cache", type=parse_bool, required=True, help="True or False")
    parser.add_argument(
        "--use_cold_start_gate",
        type=parse_bool,
        default=False,
        help="Enable cold-start gate (requires --use_vla_cache True)",
    )
    parser.add_argument(
        "--cold_start_steps",
        type=int,
        default=10,
        help="Number of initial active control steps without cache reuse",
    )
    parser.add_argument(
        "--use_reuse_lifetime_gate",
        type=parse_bool,
        default=False,
        help="Enable reuse-lifetime gate (requires --use_vla_cache True)",
    )
    parser.add_argument(
        "--max_reuse_steps",
        type=int,
        default=10,
        help="Maximum consecutive reuses before forcing recomputation",
    )
    parser.add_argument(
        "--use_attention_memory_gate",
        type=parse_bool,
        default=False,
        help="Enable cross-frame attention-memory gate (requires --use_vla_cache True)",
    )
    parser.add_argument(
        "--attention_memory_decay",
        type=float,
        default=0.8,
        help="Per-step decay gamma for the attention memory",
    )
    parser.add_argument(
        "--attention_memory_threshold",
        type=float,
        default=0.5,
        help="Protection threshold tau for the attention memory",
    )
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--pretrained_checkpoint", default=str(DEFAULT_CHECKPOINT))
    return parser.parse_args(argv)


def configure_environment():
    os.environ["PYTHONNOUSERSITE"] = "1"
    user_sites = site.getusersitepackages()
    if isinstance(user_sites, str):
        user_sites = [user_sites]
    user_sites = {os.path.abspath(path) for path in user_sites}
    sys.path[:] = [
        path for path in sys.path
        if os.path.abspath(path or os.curdir) not in user_sites
    ]
    os.environ["LIBERO_CONFIG_PATH"] = str(ROOT / ".libero")
    os.environ["HF_HOME"] = str(ROOT / "hf_cache")
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    os.environ.setdefault("MUJOCO_GL", "egl")
    sys.path.insert(0, str(ROOT / "LIBERO"))
    sys.path.insert(0, str(SRC_OPENVLA))


def git_metadata():
    try:
        commit = subprocess.check_output(
            ["git", "-C", str(ROOT), "rev-parse", "HEAD"], text=True, stderr=subprocess.DEVNULL
        ).strip()
        dirty = bool(subprocess.check_output(
            ["git", "-C", str(ROOT), "status", "--porcelain", "--untracked-files=no"],
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip())
        return {"commit": commit, "tracked_dirty": dirty}
    except (OSError, subprocess.CalledProcessError):
        return {"commit": "unknown", "tracked_dirty": "unknown"}


def write_json(path, value):
    with open(path, "w", encoding="utf-8") as output:
        json.dump(value, output, ensure_ascii=False, indent=2)
        output.write("\n")


def run(args, output_root=DEFAULT_OUTPUT_ROOT):
    configure_environment()

    import imageio
    import numpy as np
    import torch
    from libero.libero import benchmark
    from experiments.robot.libero.run_libero_eval import GenerateConfig
    from experiments.robot.libero.libero_utils import (
        get_libero_dummy_action,
        get_libero_env,
        get_libero_image,
        quat2axisangle,
    )
    from experiments.robot import openvla_utils
    from experiments.robot.robot_utils import (
        get_action,
        get_image_resize_size,
        get_model,
        invert_gripper_action,
        normalize_gripper_action,
        set_seed_everywhere,
    )

    if not 0 <= args.task_id < 10:
        raise ValueError("LIBERO-Spatial task_id must be in [0, 9]")
    if args.episode_idx < 0:
        raise ValueError("episode_idx must be non-negative")
    if args.use_cold_start_gate and not args.use_vla_cache:
        raise ValueError("--use_cold_start_gate requires --use_vla_cache True")
    if args.use_cold_start_gate and args.cold_start_steps < 0:
        raise ValueError("--cold_start_steps must be >= 0")
    if args.use_reuse_lifetime_gate and not args.use_vla_cache:
        raise ValueError("--use_reuse_lifetime_gate requires --use_vla_cache True")
    if args.use_reuse_lifetime_gate and args.max_reuse_steps < 1:
        raise ValueError("--max_reuse_steps must be >= 1")
    if args.use_attention_memory_gate and not args.use_vla_cache:
        raise ValueError("--use_attention_memory_gate requires --use_vla_cache True")
    if args.use_attention_memory_gate and not 0.0 <= args.attention_memory_decay <= 1.0:
        raise ValueError("--attention_memory_decay must be in [0, 1]")
    if args.use_attention_memory_gate and not 0.0 <= args.attention_memory_threshold <= 1.0:
        raise ValueError("--attention_memory_threshold must be in [0, 1]")

    mode = "vla_cache" if args.use_vla_cache else "baseline"
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    run_name = (
        f"task{args.task_id + 1:02d}_episode{args.episode_idx + 1:03d}_"
        f"{mode}_{timestamp}"
    )
    output_dir = Path(output_root) / run_name
    frames_dir = output_dir / "frames"
    overlays_dir = output_dir / "overlays"
    frames_dir.mkdir(parents=True, exist_ok=False)
    if args.use_vla_cache:
        overlays_dir.mkdir()

    metadata = {
        "schema_version": 1,
        "status": "running",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "task_suite": "libero_spatial",
        "task_id_zero_based": args.task_id,
        "task_number_one_based": args.task_id + 1,
        "episode_idx_zero_based": args.episode_idx,
        "episode_number_one_based": args.episode_idx + 1,
        "seed": args.seed,
        "use_vla_cache": args.use_vla_cache,
        "use_cold_start_gate": args.use_cold_start_gate,
        "cold_start_steps": args.cold_start_steps,
        "use_reuse_lifetime_gate": args.use_reuse_lifetime_gate,
        "max_reuse_steps": args.max_reuse_steps,
        "use_attention_memory_gate": args.use_attention_memory_gate,
        "attention_memory_decay": args.attention_memory_decay,
        "attention_memory_threshold": args.attention_memory_threshold,
        "checkpoint": args.pretrained_checkpoint,
        "center_crop": True,
        "num_steps_wait": 10,
        "max_control_steps": 220,
        "mujoco_gl": os.environ["MUJOCO_GL"],
        "git": git_metadata(),
        "patch_contract": {
            "grid": [16, 16],
            "patch_size_pixels": 14,
            "patch_id_base": 0,
            "vision_tokens": VISION_TOKENS,
            "reusable_ids_have_model_token_offset_removed": True,
            "selected_reuse_requires_layer_adaptive_truncation": True,
            "transformers_fork_commit": "2302fce58afa3a4f8461625b1394f9e9c8a7f1ea",
        },
    }
    write_json(output_dir / "metadata.json", metadata)

    checkpoint_path = Path(args.pretrained_checkpoint)
    if not checkpoint_path.is_absolute():
        checkpoint_path = SRC_OPENVLA / checkpoint_path
    checkpoint_path = checkpoint_path.resolve()
    metadata["checkpoint"] = str(checkpoint_path)
    write_json(output_dir / "metadata.json", metadata)

    capture = {}
    original_find_static = openvla_utils.find_static_patches
    original_selection = openvla_utils.task_relevant_selection
    try:
        cfg = GenerateConfig(
            use_vla_cache=args.use_vla_cache,
            use_cold_start_gate=args.use_cold_start_gate,
            cold_start_steps=args.cold_start_steps,
            use_reuse_lifetime_gate=args.use_reuse_lifetime_gate,
            max_reuse_steps=args.max_reuse_steps,
            use_attention_memory_gate=args.use_attention_memory_gate,
            attention_memory_decay=args.attention_memory_decay,
            attention_memory_threshold=args.attention_memory_threshold,
            pretrained_checkpoint=str(checkpoint_path),
            task_suite_name="libero_spatial",
            num_trials_per_task=1,
            seed=args.seed,
            center_crop=True,
            use_wandb=False,
        )
        cfg.unnorm_key = cfg.task_suite_name
        set_seed_everywhere(cfg.seed)

        # Model loading synchronizes prismatic code using paths relative to
        # src/openvla, matching run_eval.sh rather than the repository root.
        previous_cwd = os.getcwd()
        try:
            os.chdir(SRC_OPENVLA)
            model = get_model(cfg)
            if cfg.unnorm_key not in model.norm_stats and f"{cfg.unnorm_key}_no_noops" in model.norm_stats:
                cfg.unnorm_key = f"{cfg.unnorm_key}_no_noops"
            assert cfg.unnorm_key in model.norm_stats, f"Missing un-normalization key: {cfg.unnorm_key}"
            processor = openvla_utils.get_processor(cfg)
        finally:
            os.chdir(previous_cwd)

        # Wrap the original functions only to observe their actual inputs and
        # outputs. The original objects and return values pass through unchanged.
        find_signature = inspect.signature(original_find_static)
        selection_signature = inspect.signature(original_selection)

        def observing_find_static(*function_args, **function_kwargs):
            stable_ids = original_find_static(*function_args, **function_kwargs)
            bound = find_signature.bind(*function_args, **function_kwargs)
            bound.apply_defaults()
            capture["stable_patch_ids"] = [int(pid) for pid in stable_ids]
            capture["stable_top_k"] = int(bound.arguments["top_k"])
            capture["similarity_threshold"] = float(bound.arguments["sim_threshold"])
            return stable_ids

        def observing_selection(*function_args, **function_kwargs):
            result_image, remaining = original_selection(*function_args, **function_kwargs)
            bound = selection_signature.bind(*function_args, **function_kwargs)
            bound.apply_defaults()
            capture["reusable_patch_ids"] = sorted(int(pid) - 1 for pid in remaining)
            capture["task_relevance_top_k"] = int(bound.arguments["top_k"])
            return result_image, remaining

        openvla_utils.find_static_patches = observing_find_static
        openvla_utils.task_relevant_selection = observing_selection
    except BaseException as error:
        openvla_utils.find_static_patches = original_find_static
        openvla_utils.task_relevant_selection = original_selection
        metadata["status"] = "failed"
        metadata["error"] = repr(error)
        metadata["success"] = False
        metadata["active_control_steps"] = 0
        metadata["completed_loop"] = False
        write_json(output_dir / "metadata.json", metadata)
        raise

    env = None
    steps_path = output_dir / "steps.jsonl"
    completed = False
    success = False
    active_steps = 0
    try:
        task_suite = benchmark.get_benchmark_dict()[cfg.task_suite_name]()
        task = task_suite.get_task(args.task_id)
        initial_states = task_suite.get_task_init_states(args.task_id)
        if args.episode_idx >= len(initial_states):
            raise ValueError(
                f"episode_idx={args.episode_idx} is unavailable; "
                f"this task has {len(initial_states)} initial states"
            )
        env, task_description = get_libero_env(task, cfg.model_family, resolution=256)
        metadata["task_description"] = task_description
        write_json(output_dir / "metadata.json", metadata)

        env.reset()
        obs = env.set_init_state(initial_states[args.episode_idx])
        resize_size = get_image_resize_size(cfg)
        replay_images = []
        prev_img = None
        last_caches = None
        t = 0
        done = False

        with open(steps_path, "w", encoding="utf-8") as steps_file:
            while t < 220 + cfg.num_steps_wait:
                if t < cfg.num_steps_wait:
                    obs, reward, done, info = env.step(get_libero_dummy_action(cfg.model_family))
                    t += 1
                    continue

                img = get_libero_image(obs, resize_size)
                prev_img = img if prev_img is None else replay_images[-1]
                replay_images.append(img)
                imageio.imwrite(frames_dir / f"{active_steps:06d}.png", img)
                observation = {
                    "full_image": img,
                    "prev_image": prev_img,
                    "state": np.concatenate(
                        (
                            obs["robot0_eef_pos"],
                            quat2axisangle(obs["robot0_eef_quat"]),
                            obs["robot0_gripper_qpos"],
                        )
                    ),
                }

                capture.clear()
                previous_cache_available = bool(cfg.use_vla_cache and last_caches is not None)
                if torch.cuda.is_available():
                    torch.cuda.synchronize()
                inference_start = time.perf_counter()
                action, last_caches, result_image = get_action(
                    cfg,
                    model,
                    observation,
                    task_description,
                    processor=processor,
                    last_caches=last_caches,
                )
                if torch.cuda.is_available():
                    torch.cuda.synchronize()
                inference_ms = (time.perf_counter() - inference_start) * 1000
                model_action = action.copy()
                if args.use_vla_cache:
                    imageio.imwrite(overlays_dir / f"{active_steps:06d}.png", result_image)

                action = normalize_gripper_action(action, binarize=True)
                action = invert_gripper_action(action)
                env_action = action.copy()
                obs_before = {
                    "eef_pos": np.asarray(obs["robot0_eef_pos"]).tolist(),
                    "eef_quat": np.asarray(obs["robot0_eef_quat"]).tolist(),
                    "gripper_qpos": np.asarray(obs["robot0_gripper_qpos"]).tolist(),
                }
                obs, reward, done, info = env.step(action.tolist())

                stable_ids = capture.get("stable_patch_ids")
                base_reusable_ids = capture.get("reusable_patch_ids")
                language_model = model.language_model
                proportion_attn_var = getattr(language_model.config, "proportion_attn_var", None)
                if proportion_attn_var is None:
                    layer_reuse_proportions = None
                elif hasattr(proportion_attn_var, "detach"):
                    layer_reuse_proportions = [float(v) for v in proportion_attn_var.detach().cpu().tolist()]
                else:
                    layer_reuse_proportions = [float(v) for v in proportion_attn_var]
                if hasattr(language_model, "get_decoder"):
                    decoder = language_model.get_decoder()
                else:
                    decoder = getattr(language_model, "model", None)
                raw_pruning_loc = getattr(decoder, "pruning_loc", None) if decoder is not None else None
                if raw_pruning_loc is None:
                    raw_pruning_loc = getattr(language_model, "pruning_loc", [])
                pruning_layer_indices = [int(v) for v in raw_pruning_loc]
                configured_mask = getattr(language_model.config, "reusable_patches", None)
                if configured_mask is None:
                    configured_token_ids = None
                elif hasattr(configured_mask, "detach"):
                    configured_token_ids = [int(v) for v in configured_mask.detach().cpu().tolist()]
                else:
                    configured_token_ids = [int(v) for v in configured_mask]
                if configured_token_ids is not None:
                    reusable_ids = sorted(token_id - 1 for token_id in configured_token_ids)
                else:
                    reusable_ids = None
                reusable_count = len(reusable_ids) if reusable_ids is not None else 0
                cache_state = last_caches.get("cache_validity_state") if isinstance(last_caches, dict) else None
                if cache_state is not None and hasattr(cache_state, "attention_memory"):
                    attention_memory_values = [float(v) for v in cache_state.attention_memory.tolist()]
                    max_attention_memory = max(attention_memory_values) if attention_memory_values else 0.0
                    attention_memory_active_count = sum(
                        1 for value in attention_memory_values
                        if value >= cfg.attention_memory_threshold
                    )
                else:
                    attention_memory_values = None
                    max_attention_memory = None
                    attention_memory_active_count = None
                if (
                    cfg.use_attention_memory_gate
                    and base_reusable_ids is not None
                    and attention_memory_values is not None
                ):
                    memory_protected_ids = [
                        pid for pid in base_reusable_ids
                        if attention_memory_values[pid] >= cfg.attention_memory_threshold
                    ]
                else:
                    memory_protected_ids = None
                if base_reusable_ids is not None:
                    allowed_after_memory = set(base_reusable_ids)
                    if memory_protected_ids is not None:
                        allowed_after_memory -= set(memory_protected_ids)
                    if configured_token_ids is not None:
                        if not {token_id - 1 for token_id in configured_token_ids} <= allowed_after_memory:
                            raise RuntimeError(
                                "Configured token mask is not a subset of the base reusable patches "
                                "after attention-memory filtering"
                            )
                    configured_patch_ids = set(reusable_ids) if reusable_ids is not None else set()
                    lifetime_filtered_ids = sorted(allowed_after_memory - configured_patch_ids)
                else:
                    lifetime_filtered_ids = None
                if cache_state is not None and hasattr(cache_state, "reuse_age"):
                    reuse_age_values = [int(v) for v in cache_state.reuse_age.tolist()]
                    max_reuse_age = max(reuse_age_values) if reuse_age_values else 0
                    nonzero_reuse_age = {
                        str(pid): age for pid, age in enumerate(reuse_age_values) if age > 0
                    }
                else:
                    max_reuse_age = None
                    nonzero_reuse_age = None
                step_record = {
                    "step": active_steps,
                    "simulation_step": t,
                    "observation_before_action": obs_before,
                    "model_action": np.asarray(model_action).tolist(),
                    "environment_action": np.asarray(env_action).tolist(),
                    "cache": {
                        "enabled": bool(cfg.use_vla_cache),
                        "previous_cache_available": previous_cache_available,
                        "use_cold_start_gate": bool(cfg.use_cold_start_gate),
                        "cold_start_steps": int(cfg.cold_start_steps),
                        "cold_start_active": bool(
                            cfg.use_vla_cache
                            and cfg.use_cold_start_gate
                            and active_steps < cfg.cold_start_steps
                        ),
                        "use_reuse_lifetime_gate": bool(cfg.use_reuse_lifetime_gate),
                        "max_reuse_steps": int(cfg.max_reuse_steps),
                        "use_attention_memory_gate": bool(cfg.use_attention_memory_gate),
                        "attention_memory_decay": float(cfg.attention_memory_decay),
                        "attention_memory_threshold": float(cfg.attention_memory_threshold),
                        "attention_memory_active_patch_count": attention_memory_active_count,
                        "max_attention_memory": max_attention_memory,
                        "attention_memory": attention_memory_values if cfg.use_attention_memory_gate else None,
                        "memory_protected_patch_count": len(memory_protected_ids) if memory_protected_ids is not None else 0,
                        "memory_protected_patch_ids": memory_protected_ids,
                        "stable_patch_count": len(stable_ids) if stable_ids is not None else 0,
                        "base_reusable_patch_count": len(base_reusable_ids) if base_reusable_ids is not None else 0,
                        "base_reusable_patch_ids": base_reusable_ids,
                        "lifetime_filtered_patch_count": len(lifetime_filtered_ids) if lifetime_filtered_ids is not None else 0,
                        "lifetime_filtered_patch_ids": lifetime_filtered_ids,
                        "selected_reusable_patch_count": reusable_count,
                        "selected_reusable_ratio": reusable_count / VISION_TOKENS,
                        "stable_patch_ids": stable_ids,
                        "selected_reusable_patch_ids": reusable_ids,
                        "configured_reusable_token_ids": configured_token_ids,
                        "max_reuse_age": max_reuse_age,
                        "reuse_age_nonzero": nonzero_reuse_age,
                        "layer_reuse_proportions": layer_reuse_proportions,
                        "pruning_layer_indices": pruning_layer_indices,
                        "stable_top_k": capture.get("stable_top_k"),
                        "similarity_threshold": capture.get("similarity_threshold"),
                        "task_relevance_top_k": capture.get("task_relevance_top_k"),
                    },
                    "inference_ms": inference_ms,
                    "reward": float(reward),
                    "done": bool(done),
                }
                steps_file.write(json.dumps(step_record, ensure_ascii=False) + "\n")
                steps_file.flush()
                active_steps += 1
                if done:
                    success = True
                    break
                t += 1

        completed = True
        metadata["status"] = "completed"
    except BaseException as error:
        metadata["status"] = "failed"
        metadata["error"] = repr(error)
        raise
    finally:
        openvla_utils.find_static_patches = original_find_static
        openvla_utils.task_relevant_selection = original_selection
        try:
            if env is not None:
                env.close()
        finally:
            metadata["success"] = bool(success)
            metadata["active_control_steps"] = active_steps
            metadata["completed_loop"] = completed
            metadata["steps_file"] = "steps.jsonl"
            metadata["frames_directory"] = "frames"
            if args.use_vla_cache:
                metadata["overlays_directory"] = "overlays"
            write_json(output_dir / "metadata.json", metadata)

    print(f"Diagnostic run completed: success={success}, active_control_steps={active_steps}")
    print(f"Output: {output_dir}")
    return output_dir


def main(argv=None):
    args = parse_args(argv)
    run(args)


if __name__ == "__main__":
    main()
