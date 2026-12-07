from inference_server import modal_app
from inference_server.settings import DEFAULT_CONFIG_PATH, load_server_settings


def test_app_uses_configured_name() -> None:
    settings = load_server_settings(DEFAULT_CONFIG_PATH)
    assert modal_app.app.name == settings["modal"]["app_name"]


def test_app_defines_one_server_per_model() -> None:
    assert set(modal_app.SERVERS) == {"vlm", "diffusion"}


def test_servers_run_the_shared_serve_script() -> None:
    assert modal_app.CONTAINER_SERVE_SCRIPT_PATH.name == "serve.py"
