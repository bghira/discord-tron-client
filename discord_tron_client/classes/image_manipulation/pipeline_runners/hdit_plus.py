from .base_runner import BasePipelineRunner


class HDiTPlusPipelineRunner(BasePipelineRunner):
    def __call__(
        self,
        *,
        prompt,
        height,
        width,
        num_inference_steps,
        guidance_scale,
        generator,
        negative_prompt=None,
        num_images_per_prompt=1,
        image=None,
        user_config=None,
        **kwargs
    ):
        # Structured captions may contain literal "--" inside a JSON value.
        params = {}
        if not prompt.lstrip().startswith("{"):
            prompt, params = self._extract_parameters(prompt)
        loops = params.get("coarse_loops", (user_config or {}).get("hdit_coarse_loops"))
        return self.pipeline(
            prompt=prompt,
            negative_prompt=negative_prompt,
            image=image,
            height=int(height),
            width=int(width),
            num_images_per_prompt=int(num_images_per_prompt),
            num_inference_steps=int(
                float(params.get("num_inference_steps", num_inference_steps))
            ),
            guidance_scale=float(params.get("guidance_scale", guidance_scale)),
            coarse_loops=int(loops) if loops is not None else None,
            generator=generator,
        ).images
