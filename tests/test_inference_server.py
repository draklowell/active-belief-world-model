import importlib.util
import json
import re
import subprocess
import sys
from pathlib import Path
from types import ModuleType

import pytest

from inference_server.settings import (
    DEFAULT_CONFIG_PATH,
    SERVE_SCRIPT_PATH,
    build_client_environment,
    build_server_environment,
    describe_deployment,
    load_server_settings,
    read_secrets,
    validate_models,
)

REPO_ROOT = Path(__file__).parent.parent
KERNEL_DIR = REPO_ROOT / "src" / "kernels" / "inference-server"
DOCKERFILE_PATH = REPO_ROOT / "docker" / "inference-server" / "Dockerfile"

SETTINGS = {
    "image": "vllm/vllm-omni:v0.30.0",
    "vlm": {
        "model": "Qwen/Qwen3-VL-8B-Instruct",
        "served_model_name": "qwen3-vl",
        "max_model_len": 60000,
        "enforce_eager": True,
        "extra_args": ["--max-num-seqs", "4"],
    },
    "diffusion": {
        "model": "black-forest-labs/FLUX.2-klein-4B",
        "served_model_name": "flux2-klein",
        "extra_args": [],
    },
}


def load_module(name: str, path: Path) -> ModuleType:
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def serve() -> ModuleType:
    return load_module("inference_server_serve", SERVE_SCRIPT_PATH)


@pytest.fixture(scope="module")
def launcher() -> ModuleType:
    return load_module("host_inference_server", REPO_ROOT / "scripts" / "host_inference_server.py")


@pytest.fixture(scope="module")
def core() -> ModuleType:
    return load_module("kernel_core", KERNEL_DIR / "core.template.py")


@pytest.fixture
def server_settings(serve: ModuleType) -> dict[str, str]:
    return dict(serve.DEFAULT_SETTINGS)


class TestPlanGpuLayout:
    def test_both_models_on_one_gpu_share_it(self, serve: ModuleType) -> None:
        assert serve.plan_gpu_layout(["vlm", "diffusion"], 1) == {
            "VLM_GPU_MEMORY_UTILIZATION": "0.45"
        }

    def test_both_models_on_two_gpus_get_one_each(self, serve: ModuleType) -> None:
        assert serve.plan_gpu_layout(["vlm", "diffusion"], 2) == {
            "VLM_CUDA_VISIBLE_DEVICES": "0",
            "DIFFUSION_CUDA_VISIBLE_DEVICES": "1",
        }

    @pytest.mark.parametrize(("gpu_count", "tensor_parallel_size"), [(1, "1"), (2, "2"), (3, "2")])
    def test_vlm_alone_uses_power_of_two_tensor_parallelism(
        self, serve: ModuleType, gpu_count: int, tensor_parallel_size: str
    ) -> None:
        assert serve.plan_gpu_layout(["vlm"], gpu_count) == {
            "VLM_TENSOR_PARALLEL_SIZE": tensor_parallel_size
        }

    def test_diffusion_alone_keeps_defaults(self, serve: ModuleType) -> None:
        assert serve.plan_gpu_layout(["diffusion"], 1) == {}


class TestReadSettings:
    def test_layout_defaults_apply(self, serve: ModuleType) -> None:
        settings = serve.read_settings(["vlm", "diffusion"], 2)
        assert settings["VLM_CUDA_VISIBLE_DEVICES"] == "0"
        assert settings["VLM_GPU_MEMORY_UTILIZATION"] == "0.9"

    def test_explicit_variables_override_layout(
        self, serve: ModuleType, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("VLM_GPU_MEMORY_UTILIZATION", "0.3")
        monkeypatch.setenv("VLM_MODEL", "Qwen/Qwen3-VL-4B-Instruct")
        settings = serve.read_settings(["vlm", "diffusion"], 1)
        assert settings["VLM_GPU_MEMORY_UTILIZATION"] == "0.3"
        assert settings["VLM_MODEL"] == "Qwen/Qwen3-VL-4B-Instruct"


class TestBuildCommands:
    def test_vlm_command(self, serve: ModuleType, server_settings: dict[str, str]) -> None:
        assert serve.build_vlm_command(server_settings) == [
            "vllm",
            "serve",
            "Qwen/Qwen3-VL-8B-Instruct",
            "--host",
            "0.0.0.0",
            "--port",
            "8000",
            "--served-model-name",
            "qwen3-vl",
            "--max-model-len",
            "60000",
            "--tensor-parallel-size",
            "1",
            "--gpu-memory-utilization",
            "0.9",
            "--enforce-eager",
        ]

    def test_vlm_command_appends_api_key_and_quoted_extra_args(
        self, serve: ModuleType, server_settings: dict[str, str]
    ) -> None:
        server_settings |= {
            "API_KEY": "sk-test",
            "VLM_ENFORCE_EAGER": "false",
            "VLM_EXTRA_ARGS": "--chat-template 'a b'",
        }
        command = serve.build_vlm_command(server_settings)
        assert "--enforce-eager" not in command
        assert command[-4:] == ["--api-key", "sk-test", "--chat-template", "a b"]

    def test_vlm_command_omits_lora_flags_without_adapters(
        self, serve: ModuleType, server_settings: dict[str, str]
    ) -> None:
        assert not any("lora" in argument for argument in serve.build_vlm_command(server_settings))

    def test_vlm_command_serves_configured_lora_adapters(
        self, serve: ModuleType, server_settings: dict[str, str]
    ) -> None:
        server_settings |= {
            "API_KEY": "sk-test",
            "VLM_LORA_MODULES": "qwen3-vl-cuwm=org/cuwm qwen3-vl-belief=/adapters/belief",
            "VLM_MAX_LORA_RANK": "32",
        }
        command = serve.build_vlm_command(server_settings)
        lora_start = command.index("--enable-lora")
        assert command[lora_start : lora_start + 6] == [
            "--enable-lora",
            "--max-lora-rank",
            "32",
            "--lora-modules",
            "qwen3-vl-cuwm=org/cuwm",
            "qwen3-vl-belief=/adapters/belief",
        ]
        assert command[lora_start + 6 :] == ["--api-key", "sk-test"]

    def test_diffusion_command(self, serve: ModuleType, server_settings: dict[str, str]) -> None:
        assert serve.build_diffusion_command(server_settings) == [
            "vllm",
            "serve",
            "black-forest-labs/FLUX.2-klein-4B",
            "--omni",
            "--host",
            "0.0.0.0",
            "--port",
            "8001",
            "--served-model-name",
            "flux2-klein",
            "--num-gpus",
            "1",
        ]

    def test_diffusion_command_omits_empty_served_name(
        self, serve: ModuleType, server_settings: dict[str, str]
    ) -> None:
        server_settings |= {"DIFFUSION_SERVED_MODEL_NAME": "", "DIFFUSION_EXTRA_ARGS": "--x"}
        command = serve.build_diffusion_command(server_settings)
        assert "--served-model-name" not in command
        assert command[-1] == "--x"


class TestServeRuntime:
    def test_unreachable_server_is_unhealthy(self, serve: ModuleType) -> None:
        assert serve.is_server_healthy("http://127.0.0.1:9/health") is False

    def test_stop_servers_terminates_running_processes(self, serve: ModuleType) -> None:
        process = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])
        serve.stop_servers([process])
        assert process.returncode is not None

    def test_rejects_unknown_models(
        self, serve: ModuleType, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("MODELS", "vlm,audio")
        with pytest.raises(ValueError, match="audio"):
            serve.main()


class TestSettings:
    def test_committed_configuration_loads(self) -> None:
        settings = load_server_settings(DEFAULT_CONFIG_PATH)
        assert settings["diffusion"]["model"] == "black-forest-labs/FLUX.2-klein-4B"

    def test_lora_configuration_serves_the_text_adapter(
        self, serve: ModuleType, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        settings = load_server_settings(REPO_ROOT / "config" / "inference-server-lora.toml")
        default_settings = load_server_settings(DEFAULT_CONFIG_PATH)
        assert settings["diffusion"] == default_settings["diffusion"]
        for name, value in build_server_environment(settings, ["vlm"], {}).items():
            monkeypatch.setenv(name, value)
        command = serve.build_vlm_command(serve.read_settings(["vlm"], 1))
        lora_start = command.index("--enable-lora")
        assert command[lora_start : lora_start + 5] == [
            "--enable-lora",
            "--max-lora-rank",
            "16",
            "--lora-modules",
            "qwen3-vl-cuwm=PLACEHOLDER/qwen3-vl-8b-cuwm-lora",
        ]

    @pytest.mark.parametrize(
        ("name", "is_eager"),
        [
            ("inference-server-cuwm-teacher.toml", False),
            ("inference-server-cuwm-teacher-qwen35.toml", False),
            ("inference-server-cuwm-smoke-l4.toml", True),
        ],
    )
    def test_cuwm_teacher_configuration_reaches_the_vllm_command(
        self, serve: ModuleType, monkeypatch: pytest.MonkeyPatch, name: str, is_eager: bool
    ) -> None:
        settings = load_server_settings(REPO_ROOT / "config" / name)
        assert settings["colab"]["hostname"] == "teacher-server"
        for variable, value in build_server_environment(settings, ["vlm"], {}).items():
            monkeypatch.setenv(variable, value)
        command = serve.build_vlm_command(serve.read_settings(["vlm"], 1))
        assert command[2] == settings["vlm"]["model"]
        assert command[command.index("--served-model-name") + 1] == "cuwm-teacher"
        assert ("--enforce-eager" in command) is is_eager
        assert re.fullmatch(r"[0-9a-f]{40}", command[command.index("--revision") + 1])
        limit = command[command.index("--limit-mm-per-prompt") + 1]
        assert json.loads(limit) == {"image": 2}

    def test_image_matches_docker_inference_server(self) -> None:
        match = re.search(r"^ARG VLLM_OMNI_IMAGE=(\S+)$", DOCKERFILE_PATH.read_text(), re.M)
        assert match is not None
        assert load_server_settings(DEFAULT_CONFIG_PATH)["image"] == match.group(1)

    def test_missing_backend_table_is_rejected(self, tmp_path: Path) -> None:
        path = tmp_path / "server.toml"
        path.write_text('image = "x"\n[vlm]\nmodel = "a"\n[diffusion]\nmodel = "b"\n')
        with pytest.raises(ValueError, match=r"\[kaggle\]"):
            load_server_settings(path)

    def test_modal_deployment_runs_each_server_on_its_own_gpu(self) -> None:
        settings = load_server_settings(DEFAULT_CONFIG_PATH)
        settings["modal"] |= {"diffusion_gpu": "H100", "gpu_hourly_usd": 1.95}
        assert describe_deployment(settings, "modal") == {
            "backend": "modal",
            "image": "vllm/vllm-omni:v0.30.0",
            "gpu_hourly_usd": 1.95,
            "servers": {
                "vlm": {
                    "model": "Qwen/Qwen3-VL-8B-Instruct",
                    "served_model_name": "qwen3-vl",
                    "roles": ["policy", "cuwm_text", "belief"],
                    "instance": "vlm",
                    "gpu": "L40S",
                },
                "diffusion": {
                    "model": "black-forest-labs/FLUX.2-klein-4B",
                    "served_model_name": "flux2-klein",
                    "roles": ["cuwm_image"],
                    "instance": "diffusion",
                    "gpu": "H100",
                },
            },
        }

    @pytest.mark.parametrize(
        ("backend", "gpu", "num_gpus"),
        [
            ("vastai", "RTX_PRO_6000_WS", 1),
            ("colab", "gpu/h100", None),
            ("kaggle", "NvidiaTeslaT4", None),
        ],
    )
    def test_single_machine_backends_share_one_instance(
        self, backend: str, gpu: str, num_gpus: int | None
    ) -> None:
        deployment = describe_deployment(load_server_settings(DEFAULT_CONFIG_PATH), backend)
        assert "gpu_hourly_usd" not in deployment
        for server in deployment["servers"].values():
            assert (server["instance"], server["gpu"], server.get("num_gpus")) == (
                backend,
                gpu,
                num_gpus,
            )

    @pytest.mark.parametrize("rate", ["-1", "true", '"1.5"'])
    def test_invalid_hourly_rate_is_rejected(self, tmp_path: Path, rate: str) -> None:
        path = tmp_path / "server.toml"
        path.write_text(
            DEFAULT_CONFIG_PATH.read_text().replace(
                "[modal]\n", f"[modal]\ngpu_hourly_usd = {rate}\n"
            )
        )
        with pytest.raises(ValueError, match="modal.gpu_hourly_usd"):
            load_server_settings(path)

    @pytest.mark.parametrize("models", [[], ["vlm", "vlm"], ["audio"]])
    def test_invalid_models_are_rejected(self, models: list[str]) -> None:
        with pytest.raises(ValueError, match="models must list"):
            validate_models(models)

    def test_models_are_ordered_vlm_first(self) -> None:
        assert validate_models(["diffusion", "vlm"]) == ["vlm", "diffusion"]

    def test_server_environment_maps_tables_to_variables(self) -> None:
        environment = build_server_environment(
            SETTINGS, ["vlm", "diffusion"], {"API_KEY": "sk", "HF_TOKEN": ""}
        )
        assert environment == {
            "MODELS": "vlm,diffusion",
            "VLM_MODEL": "Qwen/Qwen3-VL-8B-Instruct",
            "VLM_SERVED_MODEL_NAME": "qwen3-vl",
            "VLM_MAX_MODEL_LEN": "60000",
            "VLM_ENFORCE_EAGER": "true",
            "VLM_EXTRA_ARGS": "--max-num-seqs 4",
            "DIFFUSION_MODEL": "black-forest-labs/FLUX.2-klein-4B",
            "DIFFUSION_SERVED_MODEL_NAME": "flux2-klein",
            "DIFFUSION_EXTRA_ARGS": "",
            "API_KEY": "sk",
        }

    def test_server_environment_reaches_serve_settings(
        self, serve: ModuleType, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        for name, value in build_server_environment(SETTINGS, ["vlm"], {}).items():
            monkeypatch.setenv(name, value)
        command = serve.build_vlm_command(serve.read_settings(["vlm"], 1))
        assert command[-2:] == ["--max-num-seqs", "4"]

    def test_read_secrets_maps_api_key(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("INFERENCE_SERVER_API_KEY", "sk-server")
        monkeypatch.setenv("HF_TOKEN", "hf_test")
        assert read_secrets() == {"API_KEY": "sk-server", "HF_TOKEN": "hf_test"}

    def test_client_environment(self) -> None:
        assert build_client_environment({"vlm": "http://a:8000", "diffusion": "https://b"}) == {
            "OPENAI_BASE_URL": "http://a:8000/v1",
            "IMAGE_BASE_URL": "https://b/v1",
        }


class TestKernel:
    def test_embed_constant_round_trips_through_python(self, launcher: ModuleType) -> None:
        text = 'line "one"\n\\path\t{"json": true}\n'
        source = launcher.embed_constant('VALUE: str = ""\nOTHER = 1\n', "VALUE", text)
        namespace: dict = {}
        exec(source, namespace)
        assert namespace["VALUE"] == text
        assert namespace["OTHER"] == 1

    def test_embed_constant_missing_definition_raises(self, launcher: ModuleType) -> None:
        with pytest.raises(RuntimeError, match="VALUE definition not found"):
            launcher.embed_constant("x = 1\n", "VALUE", "text")

    def test_template_embeds_settings_and_serve_script(self, launcher: ModuleType) -> None:
        source = (KERNEL_DIR / "core.template.py").read_text()
        source = launcher.embed_constant(source, "KERNEL_SETTINGS", json.dumps({"hostname": "h"}))
        source = launcher.embed_constant(source, "SERVE_SCRIPT", SERVE_SCRIPT_PATH.read_text())
        namespace: dict = {"__name__": "kernel"}
        exec(compile(source, "core.py", "exec"), namespace)
        assert namespace["load_kernel_settings"]() == {"hostname": "h"}
        assert namespace["SERVE_SCRIPT"] == SERVE_SCRIPT_PATH.read_text()

    def test_empty_template_settings_raise(self, core: ModuleType) -> None:
        with pytest.raises(RuntimeError, match="Embedded settings are empty"):
            core.load_kernel_settings()

    def test_read_vllm_version(self, launcher: ModuleType) -> None:
        assert launcher.read_vllm_version("vllm/vllm-omni:v0.30.0") == "0.30.0"

    def test_patch_metadata(self, launcher: ModuleType) -> None:
        result = launcher.patch_metadata("alice", "my-kernel", "NvidiaL4")
        assert result["id"] == "alice/my-kernel"
        assert result["machine_shape"] == "NvidiaL4"
        assert result["code_file"] == "core.py"
        assert "env" not in result

    def test_metadata_template_has_no_id(self) -> None:
        data = json.loads((KERNEL_DIR / "kernel-metadata.template.json").read_text())
        assert "id" not in data

    def test_tailscale_base_urls(self, launcher: ModuleType) -> None:
        assert launcher.build_tailscale_base_urls("host", ["vlm", "diffusion"]) == {
            "vlm": "http://host:8000",
            "diffusion": "http://host:8001",
        }


class TestColab:
    @pytest.mark.parametrize(
        ("accelerator", "options"), [("gpu/a100", ["--gpu", "a100"]), ("cpu", [])]
    )
    def test_parse_colab_accelerator(
        self, launcher: ModuleType, accelerator: str, options: list[str]
    ) -> None:
        assert launcher.parse_colab_accelerator(accelerator) == options

    def test_stop_colab_session_calls_cli(
        self, launcher: ModuleType, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        called: list[list[str]] = []
        monkeypatch.setattr(
            launcher.subprocess, "run", lambda command, check=False: called.append(command)
        )
        launcher.stop_colab_session("test-session")
        assert called == [["colab", "stop", "-s", "test-session"]]

    @pytest.mark.parametrize(
        ("should_request_high_mem", "high_mem"), [(False, []), (True, ["--high-mem"])]
    )
    def test_run_disables_the_output_timeout_and_forwards_the_gpu(
        self,
        launcher: ModuleType,
        monkeypatch: pytest.MonkeyPatch,
        should_request_high_mem: bool,
        high_mem: list[str],
    ) -> None:
        commands: list[list[str]] = []

        class FinishedProcess:
            stdout: list[bytes] = []
            returncode = 0

            def __init__(self, command: list[str], **_: object) -> None:
                commands.append(command)

            def wait(self) -> int:
                return self.returncode

        monkeypatch.setattr(launcher.subprocess, "Popen", FinishedProcess)
        monkeypatch.setattr(launcher, "write_kernel_core", lambda *_: None)
        monkeypatch.setattr(launcher, "stop_colab_session", lambda session_name: None)
        args = launcher.argparse.Namespace(
            gpu="gpu/G4", should_request_high_mem=should_request_high_mem, session="teacher"
        )
        launcher.run_colab(args, load_server_settings(DEFAULT_CONFIG_PATH), ["vlm"])
        assert commands == [
            [
                "colab",
                "run",
                "--gpu",
                "G4",
                *high_mem,
                "--timeout",
                "0",
                "-s",
                "teacher",
                str(launcher.CORE_PATH),
            ]
        ]


class TestVastai:
    INSTANCE = {
        "actual_status": "running",
        "public_ipaddr": "203.0.113.7\n",
        "ports": {
            "8000/tcp": [{"HostIp": "0.0.0.0", "HostPort": "41001"}],
            "8001/tcp": [{"HostIp": "0.0.0.0", "HostPort": "41002"}],
        },
    }

    def test_offer_query(self, launcher: ModuleType) -> None:
        query = launcher.build_vastai_offer_query(
            {"gpu": "RTX_A6000", "num_gpus": 2, "disk": 100, "min_cuda_version": 13.0}
        )
        assert query == (
            "gpu_name=RTX_A6000 num_gpus=2 disk_space>=100 cuda_max_good>=13.0 rentable=true"
        )

    def test_env_maps_variables_and_ports(self, launcher: ModuleType) -> None:
        env = launcher.format_vastai_env({"MODELS": "vlm,diffusion", "VLM_EXTRA_ARGS": ""})
        assert env == "-e MODELS=vlm,diffusion -p 8000:8000 -p 8001:8001"

    def test_env_rejects_whitespace(self, launcher: ModuleType) -> None:
        with pytest.raises(ValueError, match="VLM_EXTRA_ARGS"):
            launcher.format_vastai_env({"VLM_EXTRA_ARGS": "--max-num-seqs 4"})

    def test_base_urls_from_running_instance(self, launcher: ModuleType) -> None:
        assert launcher.parse_vastai_base_urls(self.INSTANCE, ["vlm", "diffusion"]) == {
            "vlm": "http://203.0.113.7:41001",
            "diffusion": "http://203.0.113.7:41002",
        }

    def test_no_base_urls_before_running(self, launcher: ModuleType) -> None:
        instance = {"actual_status": "loading", "ports": None}
        assert launcher.parse_vastai_base_urls(instance, ["vlm"]) == {}

    def test_requires_api_key(self, launcher: ModuleType, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("INFERENCE_SERVER_API_KEY", "")
        args = launcher.argparse.Namespace(gpu=None, num_gpus=None)
        with pytest.raises(ValueError, match="INFERENCE_SERVER_API_KEY"):
            launcher.run_vastai(args, load_server_settings(DEFAULT_CONFIG_PATH), ["vlm"])

    def test_rents_cheapest_offer_and_destroys_it(
        self, launcher: ModuleType, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("INFERENCE_SERVER_API_KEY", "sk")
        commands: list[list[str]] = []
        responses = {
            "search": [{"id": 7, "num_gpus": 1, "gpu_name": "RTX A6000", "dph_total": 0.5}],
            "create": {"success": True, "new_contract": 99},
            "destroy": {"success": True},
        }

        def run(command: list[str], **_: object) -> subprocess.CompletedProcess:
            commands.append(command)
            if command[1] == "show":
                raise KeyboardInterrupt
            return subprocess.CompletedProcess(command, 0, json.dumps(responses[command[1]]), "")

        monkeypatch.setattr(launcher.subprocess, "run", run)
        args = launcher.argparse.Namespace(
            gpu="RTX_4090", num_gpus=2, session="bench", poll_interval=1
        )
        launcher.run_vastai(args, load_server_settings(DEFAULT_CONFIG_PATH), ["vlm"])
        assert "gpu_name=RTX_4090 num_gpus=2" in commands[0][3]
        create = commands[1]
        assert create[:4] == ["vastai", "create", "instance", "7"]
        assert "-e API_KEY=sk" in create[create.index("--env") + 1]
        assert commands[-1] == ["vastai", "destroy", "instance", "99", "--yes"]


class TestParseArgs:
    def test_defaults(self, launcher: ModuleType, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(sys, "argv", ["host_inference_server.py", "--backend", "modal"])
        args = launcher.parse_args()
        assert args.config == DEFAULT_CONFIG_PATH
        assert args.session == "inference-server"
        assert args.models is None
        assert args.deploy is False
        assert args.should_request_high_mem is False
