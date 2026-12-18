import re

from .base_runner import BasePipelineRunner


class HDiTPlusPipelineRunner(BasePipelineRunner):
    @staticmethod
    def _extract_parameters(prompt: str) -> tuple[str, dict]:
        # Structured captions may contain literal options inside a JSON value.
        if prompt.lstrip().startswith("{"):
            return prompt, {}

        # Consume only the option and its value. A style or saved suffix can follow.
        params = {}

        def extract(match):
            params[match[1]] = match[2]
            return ""

        prompt = re.sub(
            r"(?:^|\s+)--(coarse_loops|num_inference_steps|guidance_scale)(?:=|\s+)([^\s,]+)",
            extract,
            prompt,
        )
        return prompt.strip() if params else prompt, params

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
