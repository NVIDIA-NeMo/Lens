#!/bin/bash
# =============================================================================
# OneLogger-migration example under the OTel launch layer
# =============================================================================
# Runs examples/onelogger-migration/after/train.py (the output of the
# lens-migrate-onelogger skill) the way ../pytorch-training/train_pytorch.sbatch
# runs its trainer: in the NGC PyTorch container, exporting to an OTLP collector
# already running on the node, after emitting the nv.dl.launch trace.
#
# It runs twice on the same checkpoint dir: a plain run, then a run that finds
# pretrained.ckpt and loads it, so nv.dl.training.checkpoint.load is emitted.
# The second run is a pretrained-weights load, not a resume: this trainer starts
# counting steps at 1 again, so both runs emit steps 1..20.
#
# Adapted from ../pytorch-training/train_pytorch.sbatch. Not yet run on a
# cluster.
#
#   [EDIT]      change these for your site, job and workload
#   [LAUNCH]    the launch layer, as in ../slurm-launch/otel_minimal.sbatch
#   [SHIM]      what differs from train_pytorch.sbatch: the shim's own variables
# =============================================================================

# --- [EDIT] scheduler --------------------------------------------------------
#SBATCH --job-name=lens-onelogger-migration
#SBATCH --account=example-account
#SBATCH --partition=example-partition
#SBATCH --time=00:20:00
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gpus-per-node=1
#SBATCH --output=/path/to/example-run-dir/slurm_logs/%x_%j.out

# --- [LAUNCH] head-node timestamps -------------------------------------------
# Must be the first executable lines: everything below is inside the interval
# they bound.
NV_LAUNCH_SCRIPT_START_TIME=$(date +%s.%N)
NV_LAUNCH_JOB_START_TIME=${SLURM_JOB_START_TIME:-$NV_LAUNCH_SCRIPT_START_TIME}

# --- [EDIT] paths ------------------------------------------------------------
# The NGC PyTorch image has torch; the OpenTelemetry SDK and OTLP exporter are
# installed into the container at task start (see srun below).
BASE=/path/to/example-run-dir
export CONTAINER_IMAGE=nvcr.io#nvidia/pytorch:25.06-py3
export CONTAINER_MOUNTS=/path/to/shared:/path/to/shared
RUN_DIR=${BASE}/${SLURM_JOB_ID}

# A Lens checkout on a path the container mounts. To check the skill itself
# rather than the committed example, point WORKLOAD at the train.py the skill
# wrote when it was run on before/ in a clean checkout.
export LENS_DIR=/path/to/shared/Lens
export WORKLOAD=${LENS_DIR}/examples/onelogger-migration/after/train.py
export CKPT_DIR=${RUN_DIR}/ckpt

# This checkout's nemo.lens takes precedence over any copy in the container, so
# the run uses the semconv names in this tree. The CLI runs from it too.
export PYTHONPATH=${LENS_DIR}/src${PYTHONPATH:+:$PYTHONPATH}
export NEMO_LENS="python3 -c 'import sys; from nemo.lens.cli import main; sys.exit(main())'"

# --- [EDIT] OTLP -------------------------------------------------------------
# The collector running on the node.
export OTEL_EXPORTER_OTLP_ENDPOINT=http://localhost:4317
export OTEL_EXPORTER_OTLP_INSECURE=true
export OTEL_EXPORTER_OTLP_TIMEOUT=5000
export OTEL_BSP_SCHEDULE_DELAY=200
export OTEL_BSP_EXPORT_TIMEOUT=5000

# --- [SHIM] the example's telemetry shim -------------------------------------
# The shim is off until its own ENABLED variable is set; train_pytorch.sbatch
# needs no such line because that trainer is always on. EXPORTER defaults to
# otlp. Metrics are off to match train_pytorch.sbatch's trainer.
export EXAMPLE_OTEL_ENABLED=1
export EXAMPLE_OTEL_METRICS_ENABLED=0
# default | per_step | profiling. Goodput needs per_step.
export EXAMPLE_OTEL_SPAN_GROUPS=${EXAMPLE_OTEL_SPAN_GROUPS:-per_step}
# The example reads its rank from the environment; it is one process.
export RANK=0
export WORLD_SIZE=1

mkdir -p "$CKPT_DIR"

export NV_LAUNCH_JOB_START_TIME NV_LAUNCH_SCRIPT_START_TIME
echo "[otel] SLURM_JOB_ID=${SLURM_JOB_ID} lens=${LENS_DIR}"

# --- [LAUNCH] pre-srun stamp -------------------------------------------------
# Immediately before srun: this and the in-container stamp bracket container_load.
export NV_LAUNCH_PRESRUN_TIME=$(date +%s.%N)

# --- [EDIT] srun -------------------------------------------------------------
srun --ntasks-per-node=1 \
     --container-image="$CONTAINER_IMAGE" \
     --container-mounts="$CONTAINER_MOUNTS" \
     --no-container-mount-home \
     --output="${RUN_DIR}/task-%N.log" \
     bash -c '
        # --- [EDIT] container setup ---------------------------------------
        # Before the task stamp, so the install counts toward container_load.
        pip install -q --root-user-action=ignore \
            opentelemetry-sdk opentelemetry-exporter-otlp-proto-grpc nvidia-ml-py || exit $?

        # --- [LAUNCH] in-container, per node ------------------------------
        export NV_LAUNCH_TASK_START_TIME=$(date +%s.%N)

        # Both resource-attribute stages run here, where this checkout of
        # nemo-lens is importable; the head node may not have it.
        eval "$(eval "$NEMO_LENS" set-slurm-resource-attrs --stage sbatch)" || exit $?
        eval "$(eval "$NEMO_LENS" set-slurm-resource-attrs --stage task --container-image "$CONTAINER_IMAGE")" || exit $?
        echo "[otel] resource_attributes=$OTEL_RESOURCE_ATTRIBUTES"

        # Fail fast if no collector is listening.
        COL_HOSTPORT=${OTEL_EXPORTER_OTLP_ENDPOINT#*://}
        (exec 3<>/dev/tcp/${COL_HOSTPORT%:*}/${COL_HOSTPORT##*:}) 2>/dev/null \
            || { echo "[otel] no collector at $OTEL_EXPORTER_OTLP_ENDPOINT"; exit 1; }

        export NV_LAUNCH_EXEC_TIME=$(date +%s.%N)

        # --- [LAUNCH] emit the launch trace -------------------------------
        # Backgrounded so it never delays the workload.
        eval "$NEMO_LENS" emit-spans --service nv.dl.launch \
            --span nv.dl.launch,$NV_LAUNCH_JOB_START_TIME,$NV_LAUNCH_EXEC_TIME \
            --span nv.dl.launch.scheduler_delay,$NV_LAUNCH_JOB_START_TIME,$NV_LAUNCH_SCRIPT_START_TIME,nv.dl.launch \
            --span nv.dl.launch.sbatch_script,$NV_LAUNCH_SCRIPT_START_TIME,$NV_LAUNCH_PRESRUN_TIME,nv.dl.launch \
            --span nv.dl.launch.container_load,$NV_LAUNCH_PRESRUN_TIME,$NV_LAUNCH_TASK_START_TIME,nv.dl.launch &

        # --- [EDIT] workload: a plain run, then one that loads a checkpoint ---
        # 80 samples in micro-batches of 4: 20 steps, a save every 10, one
        # validation pass at the end of the epoch.
        python3 -u "$WORKLOAD" --ckpt-dir "$CKPT_DIR" --samples 80 --save-interval 10
        RC_FRESH=$?
        # The trainer loads pretrained.ckpt when it exists; the checkpoints it
        # saves are plain state dicts, so the last one can stand in for it.
        cp "$CKPT_DIR/checkpoint_step_20.ckpt" "$CKPT_DIR/pretrained.ckpt"
        RC_COPY=$?
        python3 -u "$WORKLOAD" --ckpt-dir "$CKPT_DIR" --samples 80 --save-interval 10
        RC_LOAD=$?
        echo "[run] train.py rc: fresh=$RC_FRESH copy=$RC_COPY load=$RC_LOAD"

        wait   # for the backgrounded emit-spans to finish exporting
        [ "$RC_FRESH" = 0 ] && [ "$RC_COPY" = 0 ] && [ "$RC_LOAD" = 0 ]
     '
exit $?
