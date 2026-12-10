# <host>

Copy this file to `references/<host>.md`, named after the ssh alias, and fill it
from measurement. Host references are gitignored because they describe one
machine and its user account.

## Host

| Item         | Value                                                        |
| ------------ | ------------------------------------------------------------ |
| Access       | `ssh -o BatchMode=yes <host>`, user name                     |
| System       | OS, distribution, kernel, WSL or native                      |
| Resources    | RAM, swap, cores, free disk                                  |
| Docker       | Docker version and install method, `docker` and `kvm` groups |
| KVM          | whether `/dev/kvm` passes into containers                    |
| sudo         | passwordless or not, and how root commands are run           |
| uv           | path of the uv executable, Python 3.14 installed through uv  |
| Repository   | path of the clone, cloned over HTTPS without credentials     |
| OSWorld VM   | path and size of `docker_vm_data/Ubuntu.qcow2`               |
| Docker image | `happysixd/osworld-docker:latest`, pulled or not             |

## Values for the generic commands

| Placeholder in `SKILL.md` | Value                               |
| ------------------------- | ----------------------------------- |
| `<host>`                  | ssh alias                           |
| `<repo>`                  | repository path                     |
| `<uv>`                    | uv executable                       |
| `--num-envs`              | measured maximum (1 for smoke runs) |
| Idle available memory     | from the memory measurement         |
| Memory stop condition     | available memory threshold          |

## One-time setup

1. Install a compiler and image headers as root, for example on Ubuntu:
   `apt-get update && apt-get install --no-install-recommends -y build-essential pkg-config libjpeg-dev zlib1g-dev libfreetype6-dev`.
   numpy 1.26.4, Pillow 11.0.0, and pandas 2.2.3 build from source on Python
   3.14, so `uv sync` fails without them.
2. `curl -LsSf https://astral.sh/uv/install.sh | sh`, then
   `~/.local/bin/uv python install 3.14`.
3. Clone the repository over HTTPS, then run `<uv> sync --locked` in it.
4. `docker pull happysixd/osworld-docker`.
5. Download `https://huggingface.co/datasets/xlangai/ubuntu_osworld/resolve/main/Ubuntu.qcow2.zip`
   into `<repo>/docker_vm_data/` with `curl -L -C -`, check the size against the
   `content-length` header, and unzip it there. Doing this before the first run
   avoids several workers racing to download it.

A snap installed Docker can only bind mount paths under the home directory, so
keep the repository and VM image under `~` on such hosts.

## Memory measurement

Run `scripts/measure_environment_memory.py` from `<repo>` and record the table:

| State | Used GiB (max) | Available GiB (min) | Swap GiB | QEMU GiB |
| ----- | -------------- | ------------------- | -------- | -------- |
| idle  |                |                     |          |          |
| 1 env |                |                     |          |          |

## Earlier runs

| Date | Experiment | Setup | Result |
| ---- | ---------- | ----- | ------ |
