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

GYM_AGENT_RESPONSES = "gym.agent.responses"
GYM_CHECKPOINT_COORDINATE_COMMIT = "gym.checkpoint.coordinate.commit"
GYM_CHECKPOINT_COORDINATE_FORGET = "gym.checkpoint.coordinate.forget"
GYM_CHECKPOINT_COORDINATE_PREPARE = "gym.checkpoint.coordinate.prepare"
GYM_CHECKPOINT_COORDINATE_PREPARE_AGENT = "gym.checkpoint.coordinate.prepare.agent"
GYM_CHECKPOINT_COORDINATE_PREPARE_ENVIRONMENT = "gym.checkpoint.coordinate.prepare.environment"
GYM_CHECKPOINT_COORDINATE_PREPARE_MODEL = "gym.checkpoint.coordinate.prepare.model"
GYM_CHECKPOINT_COORDINATE_PREPARE_RESOURCES = "gym.checkpoint.coordinate.prepare.resources"
GYM_CHECKPOINT_COORDINATE_RENEW = "gym.checkpoint.coordinate.renew"
GYM_CHECKPOINT_COORDINATE_RESUME = "gym.checkpoint.coordinate.resume"
GYM_CHECKPOINT_COORDINATE_RETIRE = "gym.checkpoint.coordinate.retire"
GYM_MODEL_CHAT_COMPLETIONS = "gym.model.chat_completions"
GYM_MODEL_RESPONSES = "gym.model.responses"
GYM_ROLLOUT = "gym.rollout"
GYM_ROLLOUT_DISPATCH = "gym.rollout.dispatch"
GYM_SANDBOX_DOWNLOAD = "gym.sandbox.download"
GYM_SANDBOX_EXEC = "gym.sandbox.exec"
GYM_SANDBOX_REQUEST = "gym.sandbox.request"
GYM_SANDBOX_RESOURCE_ALLOCATION = "gym.sandbox.resource.allocation"
GYM_SANDBOX_RESOURCE_SAMPLE = "gym.sandbox.resource.sample"
GYM_SANDBOX_START = "gym.sandbox.start"
GYM_SANDBOX_STOP = "gym.sandbox.stop"
GYM_SANDBOX_UPLOAD = "gym.sandbox.upload"
GYM_SERVER_STARTUP = "gym.server.startup"
GYM_SERVER_STARTUP_CONFIGURE_APP = "gym.server.startup.configure_app"
GYM_SERVER_STARTUP_EXPOSE_TOOLS_OVER_MCP = "gym.server.startup.expose_tools_over_mcp"
GYM_SERVER_STARTUP_INIT_SERVER = "gym.server.startup.init_server"
GYM_SERVER_STARTUP_INIT_TELEMETRY = "gym.server.startup.init_telemetry"
GYM_SERVER_STARTUP_INTERPRETER_START = "gym.server.startup.interpreter_start"
GYM_SERVER_STARTUP_LOAD_CONFIG = "gym.server.startup.load_config"
GYM_SERVER_STARTUP_SETUP_WEBSERVER = "gym.server.startup.setup_webserver"
GYM_SERVER_STARTUP_UVICORN_STARTUP = "gym.server.startup.uvicorn_startup"
GYM_SERVER_STARTUP_VENV_SETUP = "gym.server.startup.venv_setup"
GYM_SERVER_STARTUP_WORKER = "gym.server.startup.worker"
GYM_SERVER_STARTUP_WORKER_CONFIGURE_APP = "gym.server.startup.worker.configure_app"
GYM_SERVER_STARTUP_WORKER_INIT_SERVER = "gym.server.startup.worker.init_server"
GYM_SERVER_STARTUP_WORKER_INIT_TELEMETRY = "gym.server.startup.worker.init_telemetry"
GYM_SERVER_STARTUP_WORKER_LOAD_CONFIG = "gym.server.startup.worker.load_config"
GYM_SERVER_STARTUP_WORKER_SETUP_WEBSERVER = "gym.server.startup.worker.setup_webserver"
GYM_SERVER_STARTUP_WORKER_UVICORN_STARTUP = "gym.server.startup.worker.uvicorn_startup"
GYM_SERVER_STARTUP_WORKER_WORKER_START = "gym.server.startup.worker.worker_start"
GYM_STARTUP = "gym.startup"
GYM_STARTUP_INIT_TELEMETRY = "gym.startup.init_telemetry"
GYM_STARTUP_LOAD_CONFIG = "gym.startup.load_config"
GYM_STARTUP_SERVER = "gym.startup.server"
GYM_STARTUP_SPAWN_SERVERS = "gym.startup.spawn_servers"
GYM_STARTUP_START_HEAD_SERVER = "gym.startup.start_head_server"
GYM_STARTUP_WAIT_FOR_HEAD_SERVER = "gym.startup.wait_for_head_server"
GYM_STARTUP_WAIT_FOR_MODEL_ENDPOINTS = "gym.startup.wait_for_model_endpoints"
GYM_STARTUP_WAIT_FOR_SERVERS = "gym.startup.wait_for_servers"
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
RL_DATA_PLANE_CLEAR = "rl.data_plane.clear"
RL_DATA_PLANE_CLOSE = "rl.data_plane.close"
RL_DATA_PLANE_GET = "rl.data_plane.get"
RL_DATA_PLANE_LIST_SAMPLE_IDS = "rl.data_plane.list_sample_ids"
RL_DATA_PLANE_LOAD_CHECKPOINT = "rl.data_plane.load_checkpoint"
RL_DATA_PLANE_PUT = "rl.data_plane.put"
RL_DATA_PLANE_REGISTER = "rl.data_plane.register"
RL_DATA_PLANE_RESTORE_SHARDS = "rl.data_plane.restore_shards"
RL_DATA_PLANE_SAVE_CHECKPOINT = "rl.data_plane.save_checkpoint"
RL_GYM_RUN_ROLLOUTS = "rl.gym.run_rollouts"
RL_IDLE_BUFFER_STARVATION = "rl.idle.buffer_starvation"
RL_IDLE_REFIT_BUBBLE = "rl.idle.refit_bubble"
RL_POLICY_LOAD_MODEL = "rl.policy.load_model"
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
RL_SETUP_NEMO_GYM_CONFIG = "rl.setup.nemo_gym_config"
RL_SETUP_RAY_INIT = "rl.setup.ray_init"
RL_SETUP_TOKENIZER = "rl.setup.tokenizer"
RL_SETUP_WORKERS = "rl.setup.workers"
RL_SFT_V2_BUILD_LOADER = "rl.sft_v2.build_loader"
RL_SFT_V2_CHECKPOINTING = "rl.sft_v2.checkpointing"
RL_SFT_V2_DRIVER = "rl.sft_v2.driver"
RL_SFT_V2_JOB = "rl.sft_v2.job"
RL_SFT_V2_POLICY_TRAINING = "rl.sft_v2.policy_training"
RL_SFT_V2_PREPARE_BATCH = "rl.sft_v2.prepare_batch"
RL_SFT_V2_READ_BATCH = "rl.sft_v2.read_batch"
RL_SFT_V2_SETUP_LOADERS = "rl.sft_v2.setup_loaders"
RL_SFT_V2_STEP = "rl.sft_v2.step"
RL_STARTUP = "rl.startup"
RL_VLLM_LOAD_MODEL = "rl.vllm.load_model"

ALL_SPANS: frozenset[str] = frozenset({
    "gym.agent.responses",
    "gym.checkpoint.coordinate.commit",
    "gym.checkpoint.coordinate.forget",
    "gym.checkpoint.coordinate.prepare",
    "gym.checkpoint.coordinate.prepare.agent",
    "gym.checkpoint.coordinate.prepare.environment",
    "gym.checkpoint.coordinate.prepare.model",
    "gym.checkpoint.coordinate.prepare.resources",
    "gym.checkpoint.coordinate.renew",
    "gym.checkpoint.coordinate.resume",
    "gym.checkpoint.coordinate.retire",
    "gym.model.chat_completions",
    "gym.model.responses",
    "gym.rollout",
    "gym.rollout.dispatch",
    "gym.sandbox.download",
    "gym.sandbox.exec",
    "gym.sandbox.request",
    "gym.sandbox.resource.allocation",
    "gym.sandbox.resource.sample",
    "gym.sandbox.start",
    "gym.sandbox.stop",
    "gym.sandbox.upload",
    "gym.server.startup",
    "gym.server.startup.configure_app",
    "gym.server.startup.expose_tools_over_mcp",
    "gym.server.startup.init_server",
    "gym.server.startup.init_telemetry",
    "gym.server.startup.interpreter_start",
    "gym.server.startup.load_config",
    "gym.server.startup.setup_webserver",
    "gym.server.startup.uvicorn_startup",
    "gym.server.startup.venv_setup",
    "gym.server.startup.worker",
    "gym.server.startup.worker.configure_app",
    "gym.server.startup.worker.init_server",
    "gym.server.startup.worker.init_telemetry",
    "gym.server.startup.worker.load_config",
    "gym.server.startup.worker.setup_webserver",
    "gym.server.startup.worker.uvicorn_startup",
    "gym.server.startup.worker.worker_start",
    "gym.startup",
    "gym.startup.init_telemetry",
    "gym.startup.load_config",
    "gym.startup.server",
    "gym.startup.spawn_servers",
    "gym.startup.start_head_server",
    "gym.startup.wait_for_head_server",
    "gym.startup.wait_for_model_endpoints",
    "gym.startup.wait_for_servers",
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
    "rl.data_plane.clear",
    "rl.data_plane.close",
    "rl.data_plane.get",
    "rl.data_plane.list_sample_ids",
    "rl.data_plane.load_checkpoint",
    "rl.data_plane.put",
    "rl.data_plane.register",
    "rl.data_plane.restore_shards",
    "rl.data_plane.save_checkpoint",
    "rl.gym.run_rollouts",
    "rl.idle.buffer_starvation",
    "rl.idle.refit_bubble",
    "rl.policy.load_model",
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
    "rl.setup.nemo_gym_config",
    "rl.setup.ray_init",
    "rl.setup.tokenizer",
    "rl.setup.workers",
    "rl.sft_v2.build_loader",
    "rl.sft_v2.checkpointing",
    "rl.sft_v2.driver",
    "rl.sft_v2.job",
    "rl.sft_v2.policy_training",
    "rl.sft_v2.prepare_batch",
    "rl.sft_v2.read_batch",
    "rl.sft_v2.setup_loaders",
    "rl.sft_v2.step",
    "rl.startup",
    "rl.vllm.load_model",
})
