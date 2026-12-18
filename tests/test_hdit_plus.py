"""CPU-only HDiT+ inference and worker integration checks, with no Hub downloads."""

import asyncio
import io
import tempfile
import unittest
from contextlib import ExitStack
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch
import torch.nn.functional as F
from diffusers import FlowMatchEulerDiscreteScheduler
from PIL import Image
from transformers import GemmaTokenizer, SiglipTextModel, T5Tokenizer, UMT5EncoderModel

from discord_tron_client.classes.image_manipulation import diffusion, pipeline
from discord_tron_client.classes.image_manipulation.pipeline_runners import runner_map
from discord_tron_client.classes.image_manipulation.pipeline_runners.overrides.hdit_plus import (
    pipeline as hdit,
)
from discord_tron_client.classes.image_manipulation.pipeline_runners.overrides.hdit_plus.transformer import (
    HDiTPlusTransformer2DModel,
    _neighborhood_attention,
)
from discord_tron_client.modules.image_generation import generator, variation


def tiny_model(**kwargs):
    return HDiTPlusTransformer2DModel(
        width_multiplier=1,
        base_widths=(64, 64, 64),
        local_depth=1,
        coarse_depth=1,
        window_size=3,
        **kwargs,
    ).eval()


def tiny_pipeline(**kwargs):
    pipe = hdit.HDiTPlusPipeline(
        tiny_model(**kwargs),
        FlowMatchEulerDiscreteScheduler(shift=3),
        None,
        None,
        None,
        None,
    )
    pipe.set_progress_bar_config(disable=True)
    return pipe


def files_for(folder):
    return {f"{folder}/config.json", f"{folder}/diffusion_pytorch_model.safetensors"}


class HDiTPlusTests(unittest.TestCase):
    def test_hub_layout(self):
        files = files_for("checkpoint-9/transformer_ema") | files_for(
            "checkpoint-100/transformer"
        )
        files.add("checkpoint-101/transformer_ema/config.json")
        self.assertEqual(hdit._transformer_folder(files), "checkpoint-100/transformer")
        files |= files_for("transformer")
        self.assertEqual(hdit._transformer_folder(files), "transformer")
        files |= files_for("transformer_ema")
        self.assertEqual(hdit._transformer_folder(files), "transformer_ema")
        self.assertEqual(hdit._transformer_folder(files, "transformer"), "transformer")
        with self.assertRaisesRegex(ValueError, "transformer_ema"):
            hdit._transformer_folder(files_for("transformer"), "transformer_ema")
        with self.assertRaisesRegex(ValueError, "weights must be"):
            hdit._transformer_folder(files, "unknown")
        with self.assertRaisesRegex(ValueError, "No complete HDiT"):
            hdit._transformer_folder({"README.md", "optimizer.bin"})

    def test_load_moe_snapshot_with_external_encoders(self):
        with tempfile.TemporaryDirectory() as root, ExitStack() as stack:
            transformer = tiny_model(
                expert_sigma_boundaries=(0.5,), expert_routing="fixed"
            )
            transformer.save_pretrained(root + "/transformer_ema")
            settings = Path(root) / "simpletuner_config.json"
            settings.write_text('{"flow_schedule_shift":2.5}', encoding="utf-8")
            info = SimpleNamespace(
                sha="abc123",
                siblings=[
                    SimpleNamespace(rfilename=f)
                    for f in files_for("transformer_ema") | {settings.name}
                ],
            )
            download = stack.enter_context(
                patch.object(hdit, "hf_hub_download", return_value=settings)
            )
            lookup = stack.enter_context(
                patch.object(hdit, "model_info", return_value=info)
            )
            encoders = [
                stack.enter_context(
                    patch.object(cls, "from_pretrained", return_value=None)
                )
                for cls in (
                    GemmaTokenizer,
                    SiglipTextModel,
                    T5Tokenizer,
                    UMT5EncoderModel,
                )
            ]
            pipe = hdit.HDiTPlusPipeline.from_pretrained(
                root, revision="test", token="token", torch_dtype=torch.float32
            )
            lookup.assert_called_once_with(root, revision="test", token="token")
            self.assertEqual(pipe.model_revision, "abc123")
            self.assertEqual(pipe.transformer_folder, "transformer_ema")
            download.assert_called_once_with(
                root, settings.name, revision="abc123", token="token"
            )
            self.assertEqual(pipe.scheduler.config.shift, 2.5)
            self.assertEqual(
                [e.call_args.args[0] for e in encoders],
                [hdit.SIGLIP_REPO] * 2 + [hdit.UMT5_REPO] * 2,
            )
            for expert, restored in zip(
                transformer.experts, pipe.transformer.experts, strict=True
            ):
                torch.testing.assert_close(
                    expert.rgb_out.weight, restored.rgb_out.weight
                )

    def test_shifted_windows_match_dense_mask_across_chunks(self):
        height, width, size = 33, 32, 5
        q, k, v = torch.randn(3, 1, height * width, 2, 64).transpose(2, 3)
        index = torch.arange(height * width)
        mask = True
        for axis, extent in [(index // width, height), (index % width, width)]:
            start = (axis - size // 2).clamp(0, extent - size)[:, None]
            mask = mask & (axis >= start) & (axis < start + size)
        expected = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
        actual = _neighborhood_attention(q, k, v, (height, width), size)
        torch.testing.assert_close(actual, expected)

    def test_fixed_and_learned_experts_shared_across_guidance(self):
        for routing in ("fixed", "learned"):
            with self.subTest(routing=routing):
                pipe = tiny_pipeline(
                    expert_sigma_boundaries=(0.5,), expert_routing=routing
                )
                model = pipe.transformer
                self.assertEqual(model.router.fixed_ids(torch.tensor([0.5])).item(), 0)
                calls = []

                def predict(index):
                    def forward(sample, sigma, siglip, *args, **kwargs):
                        calls.append((index, siglip is not None))
                        return torch.full_like(
                            sample, 0.25 if siglip is not None else 0
                        )

                    return forward

                for index, expert in enumerate(model.experts):
                    expert.forward = predict(index)
                positive = (torch.ones(1, 1, 1152), torch.ones(1, 1), None, None)
                pipe.encode_prompt = Mock(side_effect=[positive, (None,) * 4])
                with patch.object(
                    model.router,
                    "forward",
                    side_effect=[
                        torch.tensor([[1.0, 0.0]]),
                        torch.tensor([[0.0, 1.0]]),
                    ],
                ) as route:
                    images = pipe(
                        "positive",
                        negative_prompt="negative",
                        height=16,
                        width=24,
                        guidance_scale=2,
                        num_inference_steps=2,
                    ).images
                ids = [1, 0] if routing == "fixed" else [0, 1]
                self.assertEqual(
                    calls, [(idx, cond) for idx in ids for cond in (True, False)]
                )
                self.assertEqual(route.call_count, 0 if routing == "fixed" else 2)
                self.assertEqual(images[0].getpixel((0, 0)), (191, 191, 191))

    def test_rgb_edit_batch(self):
        pipe = tiny_pipeline(
            reference_conditioning=True, deep_cross_attention=True, coarse_loops=2
        )

        def sample(color):
            return pipe(
                "",
                height=16,
                width=24,
                image=Image.new("RGB", (32, 32), color),
                guidance_scale=1,
                num_inference_steps=2,
                num_images_per_prompt=2,
                generator=torch.Generator().manual_seed(42),
            ).images

        images = sample("red")
        self.assertEqual([(i.size, i.mode) for i in images], [((24, 16), "RGB")] * 2)
        self.assertEqual(images, sample("red"))
        self.assertNotEqual(images, sample("blue"))
        with self.assertRaisesRegex(ValueError, "edit checkpoint"):
            tiny_pipeline()("", height=16, width=24, image=images[0])
        with self.assertRaisesRegex(ValueError, "divisible by 8"):
            pipe("", height=17, width=24, num_inference_steps=1)

    def test_structured_caption(self):
        pipe = tiny_pipeline()
        prompt = '{"high_level_description":"a cube", "style":"red -- blue"}'
        with patch.object(hdit, "encode_stream", return_value=(None, None)) as encode:
            pipe.encode_prompt(prompt)
        self.assertEqual(encode.call_args_list[0].args[2:], (["a cube"], 256))
        self.assertEqual(encode.call_args_list[1].args[2:], ([prompt], 512))
        self.assertTrue(
            all(call.kwargs["penultimate"] for call in encode.call_args_list)
        )

    def test_inline_controls_leave_the_rest_of_the_caption_intact(self):
        runner = runner_map["hdit_plus"](
            pipeline=Mock(), pipeline_manager=Mock(), diffusion_manager=Mock()
        )
        runner(
            prompt="red cube --guidance_scale=4 --num_inference_steps 30 "
            "left of the blue sphere --coarse_loops=2, on a table --blue background",
            height=512,
            width=512,
            num_inference_steps=25,
            guidance_scale=6,
            generator=None,
        )
        args = runner.pipeline.call_args.kwargs
        self.assertEqual(
            args["prompt"],
            "red cube left of the blue sphere, on a table --blue background",
        )
        self.assertEqual(args["guidance_scale"], 4)
        self.assertEqual(args["num_inference_steps"], 30)
        self.assertEqual(args["coarse_loops"], 2)

    def test_worker_dispatch_and_cached_runner(self):
        repo = "SimpleTuner/hdit-plus-512px-edit-moe-10e"
        pipe = tiny_pipeline(reference_conditioning=True)
        pipe.model_revision = "abc123"
        pipe.transformer_folder = "transformer"
        cfg = dict(
            model=repo,
            seed=7,
            user_id=1,
            latent_refiner=True,
            tile_strength=0.5,
            resolution={"width": 24, "height": 16},
            style="base",
            negative_prompt="red",
        )
        manager = diffusion.DiffusionPipelineManager()
        manager.device = torch.device("cpu")
        worker = pipeline.PipelineRunner.__new__(pipeline.PipelineRunner)
        worker.config = Mock()
        worker.config.maximum_batch_size.return_value = 2
        worker.pipeline_manager = manager
        worker.tqdm_capture = io.StringIO()
        worker.tqdm_capture.gpu_power_consumption = 0
        worker.prompt_manager = None
        ref = Image.new("RGB", (24, 16))
        with patch.object(
            diffusion.config, "get_huggingface_api_key", return_value=None
        ), patch.object(
            diffusion.config,
            "get_config_value",
            side_effect=lambda key, default: {
                "hdit_plus_revisions": {repo: "test"},
                "hdit_plus_weights": {repo: "transformer"},
            }.get(key, default),
        ), patch.object(
            hdit.HDiTPlusPipeline, "from_pretrained", return_value=pipe
        ) as load, patch.object(
            hdit.HDiTPlusPipeline,
            "__call__",
            return_value=SimpleNamespace(images=[ref]),
        ) as run:
            for prompt, suffix, image in [
                ("red cube", "", None),
                ("red cube --coarse_loops=2", "on a table", None),
                ('{"style":"red --coarse_loops=3 cube"}', "on a table", ref),
            ]:
                cfg["positive_prompt"] = suffix
                actual = manager.get_pipe(cfg, repo, prompt_variation=image is not None)
                out = worker._generate_image_with_pipe(
                    actual, prompt, 24, 16, 3, "red", cfg, image
                )
                self.assertEqual(out[0].info["model_hash"], "abc123")
                self.assertEqual(out[0].info["hdit_plus_weights"], "transformer")
                self.assertEqual(out[0].info["seed"], "7")
        load.assert_called_once()
        self.assertEqual(load.call_args.kwargs["revision"], "test")
        self.assertEqual(load.call_args.kwargs["weights"], "transformer")
        self.assertIsInstance(
            manager.pipeline_runner["runner"], runner_map["hdit_plus"]
        )
        self.assertEqual(run.call_args_list[0].kwargs["prompt"], "red cube")
        self.assertEqual(run.call_args_list[1].kwargs["prompt"], "red cube on a table")
        self.assertEqual(run.call_args_list[1].kwargs["coarse_loops"], 2)
        self.assertEqual(
            run.call_args.kwargs["prompt"], '{"style":"red --coarse_loops=3 cube"}'
        )
        self.assertIsNone(run.call_args.kwargs["coarse_loops"])
        self.assertIs(run.call_args.kwargs["image"], ref)
        self.assertEqual(run.call_args.kwargs["num_images_per_prompt"], 2)
        self.assertEqual(run.call_args.kwargs["height"], 16)
        self.assertEqual(run.call_args.kwargs["width"], 24)

    def test_prompt_variation_preserves_edit_model(self):
        repo = "SimpleTuner/hdit-plus-512px-edit"
        payload = {
            "config": {"model": repo},
            "image_prompt": "turn it blue",
            "image_data": "image",
        }
        with patch.object(generator, "generate_image") as generate:
            asyncio.run(variation.prompt_variation(payload, None))
            generate.assert_awaited_once_with(payload, None)
            asyncio.run(variation.promptless_variation(payload, None))
            self.assertEqual(generate.await_args.args[0]["image_prompt"], "")
        self.assertEqual(payload["config"]["model"], repo)
        self.assertFalse(hdit.is_hdit_plus_model("other/some-model"))

    def test_device_selection_and_offload(self):
        manager = diffusion.DiffusionPipelineManager()
        manager.max_gpu_pipelines = 1
        for device in ("cpu", "mps", "cuda"):
            with self.subTest(device=device):
                manager.device = torch.device(device)
                cached = diffusion.PipelineRecord(Mock(), "other", device)
                target = diffusion.PipelineRecord(Mock(), "hdit", "cpu")
                manager.pipelines = {"other": cached, "hdit": target}
                with patch.object(torch.cuda, "is_available", return_value=False):
                    manager._ensure_pipeline_on_gpu("hdit")
                self.assertEqual(target.location, device)
                self.assertEqual(cached.location, "cpu")
                self.assertEqual(manager.num_pipelines_on_gpu(), int(device != "cpu"))


if __name__ == "__main__":
    unittest.main()
