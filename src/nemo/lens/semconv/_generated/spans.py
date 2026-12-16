# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# GENERATED FILE - DO NOT EDIT.
# ruff: noqa: E501  (registry ids set the line length; not ours to wrap)
#
# Regenerate after any model/ edit:
#   weaver registry generate -r src/nemo/lens/semconv/model -t templates \
#     python <out>   &&   cp <out>/*.py src/nemo/lens/semconv/_generated/
#
# tests/test_semconv_generated.py fails if this drifts from model/.
"""Span names, generated from ``semconv/model/``.

``semconv/spans.py`` re-exports these. Edit the model, not this file.
"""

GYM_CHECKPOINT_COORDINATE_COMMIT = "gym.checkpoint.coordinate.commit"
GYM_JOB = "gym.job"
GYM_MODEL_CHAT_COMPLETIONS = "gym.model.chat_completions"
GYM_MODEL_RESPONSES = "gym.model.responses"
GYM_ROLLOUT = "gym.rollout"
GYM_ROLLOUT_DISPATCH = "gym.rollout.dispatch"
GYM_SANDBOX_EXEC = "gym.sandbox.exec"
GYM_SANDBOX_START = "gym.sandbox.start"
GYM_SANDBOX_STOP = "gym.sandbox.stop"
GYM_SERVER_STARTUP = "gym.server.startup"
GYM_STARTUP = "gym.startup"
GYM_VERIFY = "gym.verify"
NV_DL_LAUNCH = "nv.dl.launch"
NV_DL_LAUNCH_COLLECTOR_START = "nv.dl.launch.collector_start"
NV_DL_LAUNCH_CONTAINER_LOAD = "nv.dl.launch.container_load"
NV_DL_LAUNCH_SBATCH_SCRIPT = "nv.dl.launch.sbatch_script"
NV_DL_LAUNCH_SCHEDULER_DELAY = "nv.dl.launch.scheduler_delay"
NV_DL_LAUNCH_WORKLOAD_STEP_START = "nv.dl.launch.workload_step_start"
NV_DL_TRAINING_CHECKPOINT_EXPOSED_SAVE = "nv.dl.training.checkpoint.exposed_save"
NV_DL_TRAINING_CHECKPOINT_LOAD = "nv.dl.training.checkpoint.load"
NV_DL_TRAINING_CHECKPOINT_LOAD_IO_READ = "nv.dl.training.checkpoint.load.io_read"
NV_DL_TRAINING_CHECKPOINT_SAVE = "nv.dl.training.checkpoint.save"
NV_DL_TRAINING_CHECKPOINT_SAVE_FINALIZE = "nv.dl.training.checkpoint.save.finalize"
NV_DL_TRAINING_CHECKPOINT_SAVE_IO_WRITE = "nv.dl.training.checkpoint.save.io_write"
NV_DL_TRAINING_CHECKPOINT_SAVE_STATE_DICT = "nv.dl.training.checkpoint.save.state_dict"
NV_DL_TRAINING_EVALUATE = "nv.dl.training.evaluate"
NV_DL_TRAINING_EVALUATE_STEP = "nv.dl.training.evaluate.step"
NV_DL_TRAINING_ITER_BLOCK = "nv.dl.training.iter_block"
NV_DL_TRAINING_ITERATION = "nv.dl.training.iteration"
NV_DL_TRAINING_ITERATION_FORWARD_BACKWARD = "nv.dl.training.iteration.forward_backward"
NV_DL_TRAINING_ITERATION_OPTIMIZER_STEP = "nv.dl.training.iteration.optimizer_step"
NV_DL_TRAINING_STARTUP = "nv.dl.training.startup"
NV_DL_TRAINING_STARTUP_ARG_PARSE = "nv.dl.training.startup.arg_parse"
NV_DL_TRAINING_STARTUP_DATALOADER = "nv.dl.training.startup.dataloader"
NV_DL_TRAINING_STARTUP_IMPORTS = "nv.dl.training.startup.imports"
NV_DL_TRAINING_STARTUP_IN_JOB_SETUP = "nv.dl.training.startup.in_job_setup"
NV_DL_TRAINING_STARTUP_MODEL_INIT = "nv.dl.training.startup.model_init"
NV_DL_TRAINING_STARTUP_PYTHON = "nv.dl.training.startup.python"
RL_CHECKPOINT_FINALIZE = "rl.checkpoint.finalize"
RL_DATA_PLANE_CAPTURE_CHECKPOINT = "rl.data_plane.capture_checkpoint"
RL_DATA_PLANE_GET = "rl.data_plane.get"
RL_DATA_PLANE_LOAD_CHECKPOINT = "rl.data_plane.load_checkpoint"
RL_DATA_PLANE_PUT = "rl.data_plane.put"
RL_DATA_PLANE_RESTORE_SHARDS = "rl.data_plane.restore_shards"
RL_DATA_PLANE_SAVE_CHECKPOINT = "rl.data_plane.save_checkpoint"
RL_GRPO_EVALUATE = "rl.grpo.evaluate"
RL_GRPO_REWARD_CALCULATION = "rl.grpo.reward_calculation"
RL_GYM_RUN_ROLLOUTS = "rl.gym.run_rollouts"
RL_IDLE_BUFFER_STARVATION = "rl.idle.buffer_starvation"
RL_IDLE_REFIT_BUBBLE = "rl.idle.refit_bubble"
RL_POLICY_LOAD_MODEL = "rl.policy.load_model"
RL_PPO_EVALUATE = "rl.ppo.evaluate"
RL_PPO_REWARD_CALCULATION = "rl.ppo.reward_calculation"
RL_SC_ADVANTAGE_CALCULATION = "rl.sc.advantage_calculation"
RL_SC_CHECKPOINTING = "rl.sc.checkpointing"
RL_SC_GENERATE_AND_PUSH = "rl.sc.generate_and_push"
RL_SC_JOB = "rl.sc.job"
RL_SC_LOGPROB_INFERENCE_PREP = "rl.sc.logprob_inference_prep"
RL_SC_POLICY_AND_REFERENCE_LOGPROBS = "rl.sc.policy_and_reference_logprobs"
RL_SC_POLICY_OPTIMIZER_STEP = "rl.sc.policy_optimizer_step"
RL_SC_POLICY_TRAINING = "rl.sc.policy_training"
RL_SC_ROLLOUT_CHECKPOINT_SAVE = "rl.sc.rollout_checkpoint.save"
RL_SC_STEP = "rl.sc.step"
RL_SC_TRAINING_PREP = "rl.sc.training_prep"
RL_SFT_V2_CHECKPOINTING = "rl.sft_v2.checkpointing"
RL_SFT_V2_DRIVER = "rl.sft_v2.driver"
RL_SFT_V2_JOB = "rl.sft_v2.job"
RL_SFT_V2_POLICY_TRAINING = "rl.sft_v2.policy_training"
RL_SFT_V2_PREPARE_BATCH = "rl.sft_v2.prepare_batch"
RL_SFT_V2_READ_BATCH = "rl.sft_v2.read_batch"
RL_SFT_V2_STEP = "rl.sft_v2.step"
RL_STARTUP = "rl.startup"
RL_VLLM_LOAD_MODEL = "rl.vllm.load_model"
RL_WEIGHT_SYNC = "rl.weight_sync"

ALL_SPANS: frozenset[str] = frozenset({
    "gym.checkpoint.coordinate.commit",
    "gym.job",
    "gym.model.chat_completions",
    "gym.model.responses",
    "gym.rollout",
    "gym.rollout.dispatch",
    "gym.sandbox.exec",
    "gym.sandbox.start",
    "gym.sandbox.stop",
    "gym.server.startup",
    "gym.startup",
    "gym.verify",
    "nv.dl.launch",
    "nv.dl.launch.collector_start",
    "nv.dl.launch.container_load",
    "nv.dl.launch.sbatch_script",
    "nv.dl.launch.scheduler_delay",
    "nv.dl.launch.workload_step_start",
    "nv.dl.training.checkpoint.exposed_save",
    "nv.dl.training.checkpoint.load",
    "nv.dl.training.checkpoint.load.io_read",
    "nv.dl.training.checkpoint.save",
    "nv.dl.training.checkpoint.save.finalize",
    "nv.dl.training.checkpoint.save.io_write",
    "nv.dl.training.checkpoint.save.state_dict",
    "nv.dl.training.evaluate",
    "nv.dl.training.evaluate.step",
    "nv.dl.training.iter_block",
    "nv.dl.training.iteration",
    "nv.dl.training.iteration.forward_backward",
    "nv.dl.training.iteration.optimizer_step",
    "nv.dl.training.startup",
    "nv.dl.training.startup.arg_parse",
    "nv.dl.training.startup.dataloader",
    "nv.dl.training.startup.imports",
    "nv.dl.training.startup.in_job_setup",
    "nv.dl.training.startup.model_init",
    "nv.dl.training.startup.python",
    "rl.checkpoint.finalize",
    "rl.data_plane.capture_checkpoint",
    "rl.data_plane.get",
    "rl.data_plane.load_checkpoint",
    "rl.data_plane.put",
    "rl.data_plane.restore_shards",
    "rl.data_plane.save_checkpoint",
    "rl.grpo.evaluate",
    "rl.grpo.reward_calculation",
    "rl.gym.run_rollouts",
    "rl.idle.buffer_starvation",
    "rl.idle.refit_bubble",
    "rl.policy.load_model",
    "rl.ppo.evaluate",
    "rl.ppo.reward_calculation",
    "rl.sc.advantage_calculation",
    "rl.sc.checkpointing",
    "rl.sc.generate_and_push",
    "rl.sc.job",
    "rl.sc.logprob_inference_prep",
    "rl.sc.policy_and_reference_logprobs",
    "rl.sc.policy_optimizer_step",
    "rl.sc.policy_training",
    "rl.sc.rollout_checkpoint.save",
    "rl.sc.step",
    "rl.sc.training_prep",
    "rl.sft_v2.checkpointing",
    "rl.sft_v2.driver",
    "rl.sft_v2.job",
    "rl.sft_v2.policy_training",
    "rl.sft_v2.prepare_batch",
    "rl.sft_v2.read_batch",
    "rl.sft_v2.step",
    "rl.startup",
    "rl.vllm.load_model",
    "rl.weight_sync",
})
