import json

from world_models.backends.stable_diffusion_image import StableDiffusionImageModel


class VLLMOmniImageModel(StableDiffusionImageModel):
    """vLLM-Omni image-editing client using its OpenAI-compatible endpoint.

    Shares image resizing, padding, response validation, and retries with the
    stable-diffusion.cpp client, but sends sampling controls as native vLLM-Omni form fields.
    A configured LoRA adapter is requested with every edit, because vLLM-Omni deactivates
    adapters for requests that do not name one.

    Args:
        model: Model identifier exposed by the image-editing server.
        max_size: Optional longest-side cap; omit to retain the source resolution.
        padding_multiple: Positive alignment divisor, defaulting to no padding.
        num_inference_steps: Optional diffusion step override; omit to use the model default.
        guidance_scale: Optional classifier-free guidance override; omit to use the model default.
        seed: Optional sampling seed; omit to use the server's default.
        lora_path: Optional PEFT adapter directory on the server or Hugging Face repository,
            which the server downloads; omit to edit with the base model.
        lora_scale: Optional adapter scale; omit to use the server's default of 1.0.
        base_url: Image endpoint URL, or IMAGE_BASE_URL from decouple when omitted.
        api_key_env: Environment variable containing the image endpoint API key.
        timeout: Request timeout in seconds.
    """

    def __init__(
        self,
        model: str,
        max_size: int | None = None,
        padding_multiple: int = 1,
        num_inference_steps: int | None = None,
        guidance_scale: float | None = None,
        seed: int | None = None,
        lora_path: str | None = None,
        lora_scale: float | None = None,
        base_url: str | None = None,
        api_key_env: str = "IMAGE_API_KEY",
        timeout: float = 300.0,
    ) -> None:
        super().__init__(
            model=model,
            max_size=max_size,
            padding_multiple=padding_multiple,
            steps=num_inference_steps,
            cfg=guidance_scale,
            seed=seed,
            base_url=base_url,
            api_key_env=api_key_env,
            timeout=timeout,
        )
        self.lora_path = lora_path
        self.lora_scale = lora_scale

    def build_edit_request(self, prompt: str) -> tuple[str, dict[str, object]]:
        """Return the unchanged prompt and the configured vLLM-Omni form fields.

        Args:
            prompt: Image-editing instruction supplied by the caller.

        Returns:
            The caller's prompt and a mapping of the configured `num_inference_steps`,
            `guidance_scale`, and `seed` form fields, and of the `lora` field holding the
            adapter as a JSON object, omitting unset controls.
        """
        adapter = {"name": self.lora_path, "path": self.lora_path, "scale": self.lora_scale}
        fields = {
            "num_inference_steps": self.steps,
            "guidance_scale": self.cfg,
            "seed": self.seed,
            "lora": (
                json.dumps({key: value for key, value in adapter.items() if value is not None})
                if self.lora_path is not None
                else None
            ),
        }
        return prompt, {name: value for name, value in fields.items() if value is not None}
