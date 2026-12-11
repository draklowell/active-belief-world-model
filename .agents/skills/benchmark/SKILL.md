---
name: benchmark
description: >-
  Run OSWorld benchmarks of the project's agents (plain Qwen3-VL or Qwen3-VL with
  CUWM) with the OSWorld Docker environments on a remote benchmark host over ssh
  and the inference server on the user's Modal account. Use this skill whenever
  the user asks to benchmark, evaluate, smoke test, resume, or rerun an agent on
  OSWorld, mentions the workstation, remote or WSL benchmarking, or wants to
  compare agents, even if they do not name a host or Modal. It covers the key
  handling rules, the approval workflow, environment sizing, launch and
  monitoring commands, stopping and cleanup, log transfer, and the report format.
---

# OSWorld benchmarks on a remote host with Modal

The benchmark runs on two machines. The OSWorld environments (Docker VMs) and
`scripts/benchmark.py` run on the **benchmark host**. The model servers run on
**Modal**, launched from **this machine** with the user's Modal login. The two
connect only through the public HTTPS URLs that the Modal launcher logs. No
ports or tunnels are needed.

## Machines

Each known host has a reference at `references/<host>.md`, named after its ssh
alias. Read it before any run: it gives the ssh alias, repository path, uv path,
environment count, memory limits, root access, setup steps, and the baseline of
earlier runs. Host references are machine specific and gitignored, so list
`references/` to find them. Only `references/host-template.md` is tracked.

The commands below use `<host>` for the ssh alias, `<repo>` for the repository
on the host, and `<uv>` for the uv executable there. Take their values from the
machine reference. A new host needs a new reference copied from
`references/host-template.md`, filled from measurement, before its first full
run.

## Security rules

These are the user's explicit rules. They protect credentials on a machine that
other people may use.

- Never transfer any SSH key anywhere.
- The Modal token stays in `~/.modal.toml` on this machine. Never copy it, never
  print it, and never send it to the host. Modal is only driven from here.
- The inference server API key reaches the host only through ssh **stdin**,
  read with `read -r VAR` into the environment of the benchmark process. Never
  put it in a file, a command-line argument, or shell history on the host.
- Generate a fresh key for each experiment and keep it on this machine only, in
  a mode 600 file in the session scratchpad. Delete it at the end.
- Mask `sk-...` whenever you show launcher or benchmark logs.
- After every run, prove the key is not on the host's disk (see Cleanup).

## Workflow and approvals

Benchmarks cost Modal GPU time and run on someone else's machine, so the user
decides when they start.

1. **Smoke run first** for any new setup, host, agent, configuration, or task
   set: one task with `--num-envs 1`, checked before anything larger. A smoke
   run the user asked for needs no separate approval.
2. **Write a precise experiment plan** and ask for approval before every full
   run. Use the plan template below. Recommend, do not survey options.
3. **After approval, run it in a separate subagent with a fresh context.** Give
   it a self-contained prompt with the full plan, the host values from the
   machine reference, these security rules, the exact commands, the stop
   conditions, and the report format. A fresh agent has none of this
   conversation, so the prompt must stand on its own.
4. Before relaying the subagent's report, verify its key claims yourself:
   `summary.json` metrics, file counts, the Modal app stopped, no containers left.

Never commit or push from this workflow unless the user asks.

### Plan template

| Item          | Value                                                        |
| ------------- | ------------------------------------------------------------ |
| Host          | ssh alias and machine reference                              |
| Code          | branch and commit in `<repo>` on the host                    |
| Agent         | agent path, config file, and its sampling settings           |
| Model         | model, vLLM image, `max_model_len`, Modal GPU, served models |
| Cost          | `gpu_hourly_usd` of `[modal]`, or none, and the cost basis   |
| Tasks         | manifest, task count, domains                                |
| Environment   | Docker provider, `--num-envs`, headless, proxy, resolution   |
| Limits        | `--max-steps`, `--sleep-after-execution`                     |
| Tags          | `--experiment-name` and `--experiment-tags`                  |
| Expected time | Modal start plus task time, stated as an estimate            |

Then list what the subagent will do, the stop conditions, where logs go, and the
caveats: one run at temperature 0 is one sample, and proxy tasks run without a
proxy. End with one plain question naming the run, for example: "Start the
subagent to run the plain Qwen3-VL agent on `small.json` (36 tasks, 4
environments on the workstation, VLM on one Modal L40S)?"

## Experiment defaults

- **Task set:** `evaluation_examples/small.json` (36 tasks) unless the user asks
  for another. For a full run use `evaluation_examples/test_nogdrive.json` (361
  tasks). Never `test_all.json` or `test_small.json`: their Google Drive and
  Google account tasks always fail without credentials.
- **Environments:** the measured maximum from the machine reference. Use 1 for
  smoke runs and for the very first run after a fresh setup. Each environment
  needs about 3.9 GiB of memory and 4 cores (the guest size is fixed inside
  `desktop_env`). On a host without a measurement, run
  `scripts/measure_environment_memory.py` from this skill first (see below).
- **Served models:** `--models vlm` for the plain agent. The CUWM agent needs
  `--models vlm diffusion` and both endpoints.
- Keep the agent configs, `--max-steps 15`, and the other benchmark defaults
  unless the user asks otherwise. Record any change in the plan.

## Commands

Set `S` to the session scratchpad directory and `REPO` to the absolute path of
this repository on this machine.

### 1. Key and Modal server (this machine)

```bash
umask 077 && python3 -c "import secrets; print('sk-' + secrets.token_urlsafe(32))" > "$S/inference_key"
```

Start the launcher as a background command (run_in_background) and keep it
running for the whole benchmark, because its health checks keep the servers warm:

```bash
cd "$REPO" && INFERENCE_SERVER_API_KEY="$(cat "$S/inference_key")" \
  uv run python scripts/host_inference_server.py --backend modal --models vlm \
  > "$S/launcher.log" 2>&1
```

Wait with a background `until` loop for `(vlm ready)` (and `(diffusion ready)`
for CUWM), also stopping on `Traceback`. Starts took 1.5 minutes with cached
weights and 3.5 minutes cold. Take `OPENAI_BASE_URL` (and `IMAGE_BASE_URL`) from
the log. It has the form
`https://<modal workspace>--abwm-inference-server-vlmserver-dev.<region>.modal.direct/v1`.
Check that a request without the key returns 401 and a tiny chat completion with
the key returns 200.

### 2. Prepare the host

```bash
ssh -o BatchMode=yes <host> 'cd <repo> && git checkout -q main && git pull --ff-only \
  && git log --oneline -1 && <uv> sync --locked \
  && ls -l /dev/kvm docker_vm_data/Ubuntu.qcow2 && docker ps -q | wc -l && free -g | sed -n 2p'
```

Expect no running containers and the idle available memory listed in the
machine reference. If a step needs root and the host has no passwordless sudo,
follow the machine reference.

### 3. Launch the benchmark (key through stdin)

Start long remote jobs with `setsid nohup ... > log 2>&1 < /dev/null &`.
Without the stdin redirect the ssh session stays open until the job ends.

Keep `read` on its own line. If `read` sits in an `&&` chain that ends with `&`,
the whole chain runs in the background with stdin at `/dev/null`, the key is
lost, and nothing starts. This happened once.

```bash
ssh -o BatchMode=yes <host> 'cd <repo> || exit 1
read -r OPENAI_API_KEY || exit 1
export OPENAI_API_KEY OPENAI_BASE_URL=<logged VLM URL>
mkdir -p .artifacts/experiments
setsid nohup <uv> run python scripts/benchmark.py \
  --agent-path agents.qwen3vl.Qwen3VLAgent --agent-config config/agent-qwen3vl.toml \
  --tasks evaluation_examples/small.json --num-envs <envs> --headless \
  --inference-backend modal \
  --experiment-name <name> --experiment-tags agent=qwen3vl task_set=small \
  > .artifacts/experiments/<name>.log 2>&1 < /dev/null &
echo "pid $!"; sleep 15; tail -3 .artifacts/experiments/<name>.log' < "$S/inference_key"
```

For CUWM, also export `IMAGE_BASE_URL` and read the key a second time into
`IMAGE_API_KEY`, sending it twice on stdin, for example
`(cat "$S/inference_key"; cat "$S/inference_key") | ssh ...`. Use
`agents.qwen3vl_cuwm.Qwen3VLCUWMAgent` with `config/agent-qwen3vl-cuwm.toml`.
CUWM with Qwen3-VL-8B has not been run live yet, so smoke test it first.

`--inference-backend modal` records the Modal GPU of each server in
`experiment.json`, so `summary.json` reports GPU busy time and, when `[modal]`
sets `gpu_hourly_usd`, an estimated cost. Keep `config/inference-server.toml`
identical on both machines, because the launcher reads it here and the
benchmark records it there.

The first log line names the experiment folder:
`.artifacts/experiments/benchmark_<agent path>_<name>_<UTC timestamp>`.

### 4. Monitor

Poll about every 60 seconds with background `until` loops, not repeated
foreground sleeps. Watch the log for `Results for`, `failed`, and
`Average score`, `free -m` on the host, and whether the process group is alive
(`ps -o pid= -g <pid>`). Do not detect the process with `pgrep -f <pattern>`
over ssh: the pattern also matches the ssh shell running the check, so the
process never looks finished.

**Stop conditions:** the first finished tasks (as many as there are
environments) all failed with the same infrastructure error, or available
memory on the host fell below the threshold in the machine reference. To stop:

```bash
ssh <host> 'kill -INT -- -<pid>; sleep 30; docker ps -q --filter ancestor=happysixd/osworld-docker | xargs -r docker stop'
```

### 5. Failures and resume

`summary.json` scores failed (`ERROR`) and never run (`MISSING`) tasks as 0. If
any exist, read each failed `task.json` error and classify it as infrastructure
or agent. Then run **one** resume pass: the identical command plus
`--resume .artifacts/experiments/<folder>`, appending to the same log (`>>`),
with the key through stdin again. Report which tasks were rerun and how they
ended. Do not resume repeatedly. The resume refuses to run if any argument
differs from `experiment.json`.

The known infrastructure failure is
`TimeoutError: VM failed to become ready within timeout period` during
`env.reset`. It usually succeeds on resume.

### 6. Cleanup

1. Stop the launcher with SIGINT to its exact PID, from
   `pgrep -f "^$REPO/.venv/bin/python scripts/host_inference_server.py"`.
   Never use a broad `pkill -f`: it matched and interrupted the calling shell
   once. Poll `uv run modal app list` until `abwm-inference-server` shows `stopped`.
2. Prove the key is not on the host's disk, sending it through stdin:
   `ssh <host> 'read -r K; grep -rlF -e "$K" <repo> ~/.bash_history 2>/dev/null | grep -v /.venv/; echo checked' < "$S/inference_key"`.
   Expect no paths.
3. Delete `$S/inference_key`.
4. Confirm `docker ps -q` is empty on the host and no `benchmark.py` remains.

### 7. Logs: two copies per experiment

The user wants images and videos to stay on the host, with only JSON coming here.

- **Host, full copy:** the experiment folder with `images/` and every
  `recording.mp4`, and the console log next to it as
  `<repo>/.artifacts/experiments/<folder>.log`.
- **This machine, JSON only:**
  `rsync -a --include='*/' --include='*.json' --include='*.jsonl' --exclude='*' <host>:<repo>/.artifacts/experiments/<folder>/ "$REPO/.artifacts/experiments/<folder>/"`,
  plus the console log as `$REPO/.artifacts/experiments/<folder>.log`. Verify
  the `task.json` count matches the manifest and that there are no `.png` or
  `.mp4` files.

## Measuring a host

`scripts/measure_environment_memory.py` starts environments one at a time and
stops adding them below 4 GiB available. Each environment resets on a
`small.json` task, idles with screenshots, resets to a second task (a VM
restart), and closes, with memory sampled every 2 seconds. Run it from `<repo>`
on a new host, or when the hardware or the OSWorld package changes, and record
the table in the machine reference:

```bash
<uv> run python <skill>/scripts/measure_environment_memory.py --max-envs 4 --output samples.csv
```

## Report format

Report only measured values, never invented ones.

01. Experiment folder, with both the host and local paths.
02. Metrics from `summary.json`: `average_score`, `num_completed`, `num_failed`,
    `num_missing`, `average_steps`, `minimum_steps`. If a resume ran, give the
    first pass numbers too.
03. A per-domain table computed with polars from the local `summary.json`:
    tasks, sum of scores, and tasks that hit the step limit.
04. Each failed or missing task with a one-line error, classified as
    infrastructure or agent, and what the resume changed.
05. Wall-clock times: Modal launch to ready, benchmark start to end, and Modal
    app uptime.
06. Model usage and cost from `summary.json`: `model_usage` requests, request
    seconds, and tokens per role, and `gpu_usage` busy seconds per server with
    `estimated_cost_usd` when a rate is set. State that the estimate is a lower
    bound from request intervals, and compare it with the Modal app uptime.
07. Lowest available memory on the host, with its sampling interval.
08. Confirmations: Modal app stopped, key not on the host, local key deleted, no
    containers left.
09. Observed anomalies, such as repeated identical actions or early `DONE` with
    score 0, from `spans.jsonl`. Keep observations separate from explanations.
10. The single-sample caveat, and a comparison against the baseline in the
    machine reference when the setup matches.
