# Copyright 2026 Huawei Technologies Co., Ltd.
# SPDX-License-Identifier: BSD-3-Clause

"""DeepSeek V4.1 image preprocessing and packed next-token collation."""

import math
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageOps
from torchtitan.components.data import DatasetBuildContext, TextCollator, TextSequence
from torchtitan.components.data.types import TokenizedTrainingMicrobatch
from torchtitan.components.loss import IGNORE_INDEX

from .vision import ImageBatch, ImageLayout, ImageSpan


IMAGE_PLACEHOLDER = "<｜deepseek_image｜>"


def _resize_grid(width: int, height: int, *, layout: ImageLayout) -> tuple[int, int]:
    patch = layout.patch_size
    if layout.max_width_to_height_ratio is not None:
        width = min(width, height * layout.max_width_to_height_ratio)
    if width * height < layout.min_pixels:
        scale = math.sqrt(layout.min_pixels / (width * height))
        height, width = int(height * scale), int(width * scale)

    rows, cols = math.ceil(height / patch), math.ceil(width / patch)
    budget = layout.max_image_tokens
    if layout.span_length(rows, cols) <= budget:
        return rows, cols

    # The reference budgets both raster features and one newline per output row.
    aspect = height / width
    max_cols = math.sqrt((budget - 2) / aspect + 0.25) - 0.5
    max_rows = max_cols * aspect
    ratio = layout.downsample_ratio
    if max_cols < 1:
        return ((budget - 2) // 2) * ratio, ratio
    if max_rows < 1:
        return ratio, (budget - 3) * ratio
    row_limit, col_limit = math.floor(max_rows) * ratio, math.floor(max_cols) * ratio
    scale = min(row_limit * patch / height, col_limit * patch / width)
    return (
        min(row_limit, max(1, int(height * scale / patch))),
        min(col_limit, max(1, int(width * scale / patch))),
    )


def image_to_patches(
    image: Image.Image, *, layout: ImageLayout
) -> tuple[torch.Tensor, int, int]:
    """Resize/pad RGB pixels and return BF16 raster patches flattened in CHW order."""
    image = image.convert("RGB")
    num_rows, num_cols = _resize_grid(image.width, image.height, layout=layout)
    patch = layout.patch_size
    size = (num_cols * patch, num_rows * patch)
    max_ratio = layout.max_width_to_height_ratio
    if max_ratio is not None and image.width >= max_ratio * image.height:
        image = image.resize(size)
    else:
        image = ImageOps.pad(image, size, color=(127, 127, 127))
    pixels_HWC = torch.from_numpy(np.array(image, dtype=np.float32))
    pixels_HWC = ((pixels_HWC / 255 - 0.5) / 0.5).to(torch.bfloat16)
    patches_PK = (
        pixels_HWC.reshape(num_rows, patch, num_cols, patch, 3)
        .permute(0, 2, 4, 1, 3)
        .reshape(num_rows * num_cols, -1)
    )
    return patches_PK, num_rows, num_cols


def _render_messages(messages: Sequence[dict]) -> str:
    parts = ["<｜begin▁of▁sentence｜>"]
    for index, message in enumerate(messages):
        role = message["role"]
        content = message["content"]
        if isinstance(content, str):
            content = content.replace("<image>", IMAGE_PLACEHOLDER)
        else:
            media_parts = []
            for part in content:
                if part["type"] in {"image", "image_url"}:
                    media_parts.append(IMAGE_PLACEHOLDER)
                elif part["type"] == "text":
                    media_parts.append(part["text"])
                else:
                    raise ValueError(f"Unsupported V4.1 media type: {part['type']!r}")
            content = "\n\n".join(media_parts)
        if role == "system":
            parts.extend(("<｜System｜>", content))
        elif role == "user":
            parts.extend(("<｜User｜>", content))
            if index + 1 == len(messages) or messages[index + 1]["role"] == "assistant":
                parts.append("<｜Assistant｜></think>")
        elif role == "assistant":
            parts.extend((content, "<｜end▁of▁sentence｜>"))
        else:
            raise ValueError(f"Unsupported V4.1 message role: {role!r}")
    return "".join(parts)


class VisionCollator(TextCollator):
    """Pack whole image/text documents using Titan's text collation and counts."""

    @dataclass(kw_only=True, slots=True)
    class Config(TextCollator.Config):
        image_token_id: int
        layout: ImageLayout
        num_documents: int = 2
        alignment: int = 1
        image_root: str = "."

        def __post_init__(self) -> None:
            if min(self.num_documents, self.alignment) < 1 or self.image_token_id < 0:
                raise ValueError("Invalid DeepSeek V4.1 vision collator configuration")

    def __init__(self, config: Config, *, context: DatasetBuildContext) -> None:
        super().__init__(config, context=context)
        if context.num_mtp_layers:
            raise ValueError("DeepSeek V4.1 vision does not support MTP")
        self.config = config
        self.max_context_length = context.max_context_length
        self.tokenizer = context.tokenizer
        marker_ids = self._encode(IMAGE_PLACEHOLDER)
        self._tokenizer_has_image_token = marker_ids == [config.image_token_id]
        if len(marker_ids) == 1 and not self._tokenizer_has_image_token:
            raise ValueError("Tokenizer and collator image token IDs differ")

    def _encode(self, text: str) -> list[int]:
        return self.tokenizer.encode(text, add_bos=False, add_eos=False)

    def num_rows_per_microbatch(self) -> int:
        return self.config.num_documents

    def __call__(self, rows: Sequence[dict]) -> TokenizedTrainingMicrobatch:
        text_rows = []
        patches = []
        spans = []
        offset = 0
        for row in rows:
            text = row["text"] if "text" in row else _render_messages(row["messages"])
            image_records = row.get("images") or []
            image_id = self.config.image_token_id
            if self._tokenizer_has_image_token:
                tokens = self._encode(text)
            else:
                tokens = []
                for index, part in enumerate(text.split(IMAGE_PLACEHOLDER)):
                    if index:
                        tokens.append(image_id)
                    tokens.extend(self._encode(part))
            if tokens.count(image_id) != len(image_records):
                raise ValueError(
                    "Image placeholder count does not match the images column"
                )
            eos = self.tokenizer.eos_id
            if eos is None:
                raise ValueError("DeepSeek V4.1 vision collation requires an EOS token")
            if not tokens or tokens[-1] != eos:
                tokens.append(eos)
            if not any(token != image_id for token in tokens[1:]):
                raise ValueError("A V4.1 document needs at least one text target")

            expanded = []
            images = iter(image_records)
            for token in tokens:
                if token != image_id:
                    expanded.append(token)
                    continue
                image = next(images)
                if isinstance(image, Image.Image):
                    pixels_PK, height, width = image_to_patches(
                        image, layout=self.config.layout
                    )
                else:
                    with Image.open(Path(self.config.image_root) / image) as source:
                        pixels_PK, height, width = image_to_patches(
                            source, layout=self.config.layout
                        )
                spans.append(ImageSpan(offset + len(expanded), height, width))
                patches.append(pixels_PK)
                expanded.extend(
                    [image_id] * self.config.layout.span_length(height, width)
                )

            inputs = expanded[:-1]
            labels = [
                IGNORE_INDEX if target == image_id else target
                for target in expanded[1:]
            ]
            num_valid = len(inputs)
            num_padding = -num_valid % self.config.alignment
            length = num_valid + num_padding
            if length > self.max_context_length:
                raise ValueError(
                    f"Expanded V4.1 document has {length} tokens after alignment, "
                    f"exceeding context length {self.max_context_length}"
                )
            text_rows.append(
                TextSequence(
                    input_ids=np.array(inputs + [0] * num_padding, dtype=np.int64),
                    labels=np.array(
                        labels + [IGNORE_INDEX] * num_padding, dtype=np.int64
                    ),
                    padding_mask=np.arange(length) >= num_valid,
                )
            )
            offset += length

        batch = super().__call__(text_rows)
        if spans:
            batch.model_kwargs["images"] = ImageBatch(torch.cat(patches), tuple(spans))
        return batch
