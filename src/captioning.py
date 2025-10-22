"""Wrapper for generating image captions through OpenAI APIs."""
from __future__ import annotations

import base64
from pathlib import Path
from typing import Optional

from openai import OpenAI

from .config import get_openai_api_key


class CaptioningService:
    def __init__(self, client: Optional[OpenAI] = None) -> None:
        api_key = get_openai_api_key()
        if client is not None:
            self._client = client
        else:
            if not api_key:
                raise RuntimeError("OPENAI_API_KEY is not configured")
            self._client = OpenAI(api_key=api_key)

    def generate_caption(self, image_path: Path) -> str:
        """Produce a succinct caption for the provided image."""
        with image_path.open("rb") as f:
            image_bytes = f.read()
        image_base64 = base64.b64encode(image_bytes).decode("utf-8")
        prompt = "Provide a concise, natural-language caption for this image."
        response = self._client.responses.create(
            model="gpt-4.1-mini",
            input=[
                {
                    "role": "user",
                    "content": [
                        {"type": "input_text", "text": prompt},
                        {"type": "input_image", "image_url": f"data:image/png;base64,{image_base64}"},
                    ],
                }
            ],
        )
        return response.output_text.strip()
