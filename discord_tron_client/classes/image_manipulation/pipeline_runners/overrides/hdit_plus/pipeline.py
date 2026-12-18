# SPDX-License-Identifier: AGPL-3.0-or-later
# Adapted for inference from SimpleTuner's helpers/models/hdit_plus (7ae01f5aa).
"""Load SimpleTuner training checkpoints and sample directly in RGB."""

import json
import re
from pathlib import PurePosixPath

import torch
from diffusers import DiffusionPipeline, FlowMatchEulerDiscreteScheduler
from diffusers.image_processor import VaeImageProcessor
from diffusers.pipelines.pipeline_utils import ImagePipelineOutput
from diffusers.utils.torch_utils import randn_tensor
from huggingface_hub import hf_hub_download, model_info

from .text import SIGLIP_LENGTH, SIGLIP_REPO, UMT5_LENGTH, UMT5_REPO, encode_stream, siglip_prompt
from .transformer import HDiTPlusTransformer2DModel


def is_hdit_plus_model(model_id: str) -> bool:
    return bool(re.search(r"(?:^|/)hdit(?:[-_]?plus|\+)(?:[-_]|$)", model_id, re.I))


def _transformer_folder(files: set[str], weights: str | None = None) -> str:
    """Prefer a complete root export, then the highest numbered checkpoint."""
    if weights not in (None, "transformer", "transformer_ema"):
        raise ValueError("HDiT+ weights must be 'transformer' or 'transformer_ema'.")
    candidates = []
    for filename in files:
        match = re.fullmatch(r"(?:checkpoint-(\d+)/)?(transformer(?:_ema)?)/config.json", filename)
        if match:
            step, kind = match.groups()
            if weights is not None and kind != weights:
                continue
            folder = filename.rsplit("/", 1)[0]
            if f"{folder}/diffusion_pytorch_model.safetensors" in files:
                candidates.append((step is None, int(step or 0), kind == "transformer_ema", folder))
    if not candidates:
        raise ValueError(f"No complete HDiT+ {weights or 'transformer'} checkpoint found in this repository.")
    return max(candidates)[-1]


class HDiTPlusPipeline(DiffusionPipeline):
    def __init__(self, transformer, scheduler, text_encoder, tokenizer, text_encoder_2, tokenizer_2):
        super().__init__()
        self.image_processor = VaeImageProcessor(vae_scale_factor=1, do_convert_rgb=True)
        self.register_modules(
            transformer=transformer,
            scheduler=scheduler,
            text_encoder=text_encoder,
            tokenizer=tokenizer,
            text_encoder_2=text_encoder_2,
            tokenizer_2=tokenizer_2,
        )

    @classmethod
    def from_pretrained(cls, model_id, *, torch_dtype=torch.bfloat16, token=None, revision=None, weights=None):
        from transformers import GemmaTokenizer, SiglipTextModel, T5Tokenizer, UMT5EncoderModel

        # Training repositories can change between fetching config and weights.
        info = model_info(model_id, revision=revision, token=token)
        files = {item.rfilename for item in info.siblings}
        folder = _transformer_folder(files, weights)
        settings = str(PurePosixPath(folder).parent / "simpletuner_config.json")
        shift = 3.0
        if settings in files:
            filename = hf_hub_download(model_id, settings, revision=info.sha, token=token)
            with open(filename, encoding="utf-8") as handle:
                shift = json.load(handle).get("flow_schedule_shift", shift) or 1.0
        transformer = HDiTPlusTransformer2DModel.from_pretrained(
            model_id,
            subfolder=folder,
            revision=info.sha,
            torch_dtype=torch_dtype,
            token=token,
            use_safetensors=True,
        )
        pipeline = cls(
            transformer=transformer,
            scheduler=FlowMatchEulerDiscreteScheduler(shift=float(shift)),
            text_encoder=SiglipTextModel.from_pretrained(SIGLIP_REPO, torch_dtype=torch_dtype, token=token),
            tokenizer=GemmaTokenizer.from_pretrained(SIGLIP_REPO, token=token),
            text_encoder_2=UMT5EncoderModel.from_pretrained(UMT5_REPO, torch_dtype=torch_dtype, token=token),
            tokenizer_2=T5Tokenizer.from_pretrained(UMT5_REPO, token=token),
        )
        pipeline.model_revision = info.sha
        pipeline.transformer_folder = folder
        return pipeline

    def encode_prompt(self, prompt):
        if not prompt or not prompt.strip():
            return (None, None, None, None)
        penultimate = self.transformer.config.text_attention_interval is None
        return (
            *encode_stream(
                self.tokenizer, self.text_encoder, [siglip_prompt(prompt)], SIGLIP_LENGTH, penultimate=penultimate
            ),
            *encode_stream(self.tokenizer_2, self.text_encoder_2, [prompt], UMT5_LENGTH, penultimate=penultimate),
        )

    @torch.inference_mode()
    def __call__(
        self,
        prompt,
        *,
        height,
        width,
        image=None,
        negative_prompt=None,
        num_inference_steps=30,
        guidance_scale=4.0,
        num_images_per_prompt=1,
        coarse_loops=None,
        generator=None,
    ):
        batch = num_images_per_prompt
        if batch < 1 or num_inference_steps < 1:
            raise ValueError("HDiT+ needs at least one image and one inference step.")
        device = self._execution_device
        dtype = self.transformer.dtype
        reference = None
        if image is not None:
            if not self.transformer.config.reference_conditioning:
                raise ValueError("Use an HDiT+ edit checkpoint to supply a reference image.")
            reference = self.image_processor.preprocess(image, height=height, width=width)
            reference = reference.to(device=device, dtype=dtype).expand(batch, -1, -1, -1)

        positive = self.encode_prompt(prompt)
        if guidance_scale > 1:
            negative = self.encode_prompt(negative_prompt)

        sample = randn_tensor((batch, 3, height, width), generator=generator, device=device, dtype=dtype)
        self.scheduler.set_timesteps(num_inference_steps, device=device)
        sigmas = self.scheduler.sigmas.to(device=device, dtype=torch.float32)
        kwargs = dict(reference=reference, coarse_loops=coarse_loops)
        for step in self.progress_bar(range(num_inference_steps)):
            sigma = sigmas[step]
            denoiser = self.transformer.denoiser(sigma, positive)
            clean = denoiser(sample, sigma.expand(batch), *positive, **kwargs)
            if guidance_scale > 1:
                uncond = denoiser(sample, sigma.expand(batch), *negative, **kwargs)
                clean = torch.lerp(uncond.float(), clean.float(), guidance_scale)
            # Euler in clean-pixel coordinates, on the shifted flow schedule.
            ratio = sigmas[step + 1] / sigma
            sample = (sample.float() * ratio + clean.float() * (1 - ratio)).to(dtype)

        return ImagePipelineOutput(images=self.image_processor.postprocess(sample.float(), output_type="pil"))
