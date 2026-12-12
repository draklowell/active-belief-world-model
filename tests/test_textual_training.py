from pathlib import Path

import pytest
import torch

from training.config import LoraSettings, load_textual_config

CONFIG = Path(__file__).resolve().parents[1] / "config" / "training" / "textual.toml"


def test_sparse_completion_loss_matches_qwen_dense_loss(tmp_path: Path) -> None:
    """Compare the optimized completion loss with the Qwen causal loss and check LoRA gradients."""
    pytest.importorskip("peft")
    pytest.importorskip("transformers")
    from transformers import Qwen3VLConfig, Qwen3VLForConditionalGeneration

    from training.textual import (
        add_textual_lora,
        collate_transition_batch,
        completion_loss,
        verify_and_select_textual_adapter,
    )

    torch.manual_seed(2026)
    model_config = Qwen3VLConfig.from_dict(
        {
            "text_config": {
                "vocab_size": 24,
                "hidden_size": 16,
                "intermediate_size": 32,
                "num_hidden_layers": 1,
                "num_attention_heads": 2,
                "num_key_value_heads": 1,
                "head_dim": 8,
                "rope_parameters": {"rope_type": "default", "mrope_section": [2, 1, 1]},
            },
            "vision_config": {
                "depth": 1,
                "hidden_size": 16,
                "intermediate_size": 32,
                "num_heads": 2,
                "out_hidden_size": 16,
                "num_position_embeddings": 16,
                "deepstack_visual_indexes": [],
            },
            "image_token_id": 20,
            "video_token_id": 21,
            "vision_start_token_id": 22,
            "vision_end_token_id": 23,
        }
    )
    base = Qwen3VLForConditionalGeneration(model_config)
    model = add_textual_lora(
        base,
        LoraSettings(
            rank=2,
            alpha=4,
            target_modules=r"model\.language_model\.layers\.\d+\.self_attn\.q_proj",
        ),
        False,
        False,
    )
    image = {
        "image_grid_thw": torch.tensor([[1, 2, 2]]),
        "pixel_values": torch.zeros(4, 1536),
    }
    examples = [
        image
        | {
            "input_ids": [22, 20, 23, 4, 5, 6, 7, 8],
            "attention_mask": [1] * 8,
            "mm_token_type_ids": [0, 1, 0, 0, 0, 0, 0, 0],
            "labels": [-100, -100, -100, -100, -100, 6, 7, 8],
        },
        image
        | {
            "input_ids": [1, 22, 20, 23, 5, 9, 10],
            "attention_mask": [1] * 7,
            "mm_token_type_ids": [0, 0, 1, 0, 0, 0, 0],
            "labels": [-100, -100, -100, -100, -100, 9, 10],
        },
    ]
    batch = collate_transition_batch(examples, 0)
    assert torch.equal(batch["completion_positions"], torch.tensor([4, 5, 6]))
    dense_inputs = {key: value for key, value in batch.items() if key != "completion_positions"}
    with torch.no_grad():
        expected = model(**dense_inputs, use_cache=False).loss
    loss, output = completion_loss(model, batch)
    assert output.logits is not None
    assert output.logits.shape == (2, 3, 24)
    torch.testing.assert_close(loss, expected)
    scaled, _ = completion_loss(model, batch, num_items_in_batch=10)
    torch.testing.assert_close(scaled, expected / 2)
    optimizer = torch.optim.AdamW(
        [parameter for parameter in model.parameters() if parameter.requires_grad], lr=0.01
    )
    before = {name: parameter.detach().clone() for name, parameter in model.named_parameters()}
    loss.backward()
    optimizer.step()
    updated = []
    for name, parameter in model.named_parameters():
        if parameter.requires_grad:
            assert "lora_" in name and ".language_model." in name
            assert parameter.grad is not None and torch.isfinite(parameter.grad).all()
            updated.append(not torch.equal(parameter, before[name]))
        else:
            assert parameter.grad is None
            assert torch.equal(parameter, before[name])
    assert any(updated)
    model.save_pretrained(str(tmp_path), safe_serialization=True)
    verify_and_select_textual_adapter(model, tmp_path, tmp_path)
    assert model.active_adapter == "verify_final"


def test_probe_has_an_independent_name_and_bounded_schedule(tmp_path: Path) -> None:
    """Keep smoke checkpoints separate and save the first recoverable step."""
    pytest.importorskip("peft")
    pytest.importorskip("transformers")
    from training.textual import build_textual_probe_config, build_training_arguments

    original = load_textual_config(CONFIG)
    smoke = build_textual_probe_config(original, "smoke")
    cpu_probe = smoke.model_copy(
        update={"runtime": smoke.runtime.model_copy(update={"precision": "fp32"})}
    )
    args = build_training_arguments(cpu_probe, tmp_path)
    assert smoke.output.run_name == f"{original.output.run_name}-smoke"
    assert smoke.optimization.max_steps == 4
    assert smoke.optimization.gradient_accumulation_steps == 1
    assert smoke.evaluation.generation_samples == 1
    assert args.save_steps == args.eval_steps == 2
    assert original.optimization.max_steps is None


def test_validation_with_and_without_belief_selects_on_the_mean_loss(tmp_path: Path) -> None:
    """Log both validation losses and their mean as the loss that selects the best adapter."""
    pytest.importorskip("peft")
    pytest.importorskip("transformers")
    from functools import partial

    from torch.utils.data import Dataset
    from transformers import Qwen3VLConfig, Qwen3VLForConditionalGeneration, Qwen3VLProcessor

    from training.runtime import RunMonitor
    from training.textual import (
        VALIDATION_WITH_BELIEF,
        VALIDATION_WITHOUT_BELIEF,
        CompletionTrainer,
        add_textual_lora,
        build_training_arguments,
        collate_transition_batch,
    )

    torch.manual_seed(2026)
    model_config = Qwen3VLConfig.from_dict(
        {
            "text_config": {
                "vocab_size": 24,
                "hidden_size": 16,
                "intermediate_size": 32,
                "num_hidden_layers": 1,
                "num_attention_heads": 2,
                "num_key_value_heads": 1,
                "head_dim": 8,
                "rope_parameters": {"rope_type": "default", "mrope_section": [2, 1, 1]},
            },
            "vision_config": {
                "depth": 1,
                "hidden_size": 16,
                "intermediate_size": 32,
                "num_heads": 2,
                "out_hidden_size": 16,
                "num_position_embeddings": 16,
                "deepstack_visual_indexes": [],
            },
            "image_token_id": 20,
            "video_token_id": 21,
            "vision_start_token_id": 22,
            "vision_end_token_id": 23,
        }
    )
    model = add_textual_lora(
        Qwen3VLForConditionalGeneration(model_config),
        LoraSettings(
            rank=2, alpha=4, target_modules=r"model\.language_model\.layers\.\d+\.self_attn\.q_proj"
        ),
        False,
        False,
    )
    image = {"image_grid_thw": torch.tensor([[1, 2, 2]]), "pixel_values": torch.zeros(4, 1536)}

    def build_example(prompt: list[int], completion: list[int]) -> dict:
        input_ids = [22, 20, 23, *prompt, *completion]
        return image | {
            "sample_id": "trajectory-a/1",
            "input_ids": input_ids,
            "attention_mask": [1] * len(input_ids),
            "mm_token_type_ids": [0, 1] + [0] * (len(input_ids) - 2),
            "labels": [-100] * (len(input_ids) - len(completion)) + completion,
        }

    class EncodedExamples(Dataset):
        def __init__(self, examples: list[dict]) -> None:
            self.examples = examples

        def __len__(self) -> int:
            return len(self.examples)

        def __getitem__(self, index: int) -> dict:
            return self.examples[index]

    with_belief = EncodedExamples([build_example([4, 5, 11, 12, 13], [6, 7, 8])])
    without_belief = EncodedExamples([build_example([4, 5], [6, 7, 8])])
    original = load_textual_config(CONFIG)
    config = original.model_copy(
        update={
            "runtime": original.runtime.model_copy(
                update={"precision": "fp32", "dataloader_workers": 0, "pin_memory": False}
            ),
            "output": original.output.model_copy(update={"output_dir": tmp_path}),
        }
    )
    trainer = CompletionTrainer(
        monitor=RunMonitor(tmp_path, config),
        model=model,
        args=build_training_arguments(config, tmp_path),
        data_collator=partial(collate_transition_batch, pad_token_id=0),
        train_dataset=with_belief,
        eval_dataset={
            VALIDATION_WITH_BELIEF: with_belief,
            VALIDATION_WITHOUT_BELIEF: without_belief,
        },
        processing_class=Qwen3VLProcessor.__new__(Qwen3VLProcessor),
        callbacks=[],
    )
    metrics = trainer.evaluate()
    losses = (metrics["eval_with_belief_loss"], metrics["eval_without_belief_loss"])
    assert losses[0] != losses[1]
    assert metrics["eval_loss"] == pytest.approx(sum(losses) / 2)
    assert trainer.state.log_history[-1]["eval_loss"] == metrics["eval_loss"]
    assert trainer.monitor.event_seconds.keys() == {"validation"}
