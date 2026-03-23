# Copyright 2025 starVLA community. All rights reserved.
# Cambrian-S (Qwen2 + LLaVA-style vision) backbone adapter for StarVLA.
# Relies on the upstream `cambrian` package (e.g. starvla/cambrian-s).

from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers.modeling_outputs import CausalLMOutputWithPast

from accelerate.logging import get_logger

logger = get_logger(__name__)


def _ensure_cambrian_on_path() -> Path:
    env_root = os.environ.get("CAMBRIAN_REPO", "").strip()
    if env_root:
        root = Path(env_root).resolve()
    else:
        root = Path(__file__).resolve().parents[5] / "cambrian-s"
    s = str(root)
    if s not in sys.path:
        sys.path.insert(0, s)
    return root


class _Cambrian_VL_Interface(nn.Module):
    """
    Wraps CambrianQwenForCausalLM for StarVLA (QwenGR00T / QwenPI).
    Batches vision encoding across all samples to maximize GPU utilization.
    """

    def __init__(self, config: Optional[dict] = None, **kwargs):
        super().__init__()
        _ensure_cambrian_on_path()
        from cambrian.constants import IMAGE_TOKEN_INDEX as CAMBRIAN_IMAGE_TOKEN_INDEX
        from cambrian.conversation import conv_templates
        from cambrian.mm_utils import get_model_name_from_path, process_images, tokenizer_image_token
        from cambrian.model.builder import load_pretrained_model

        self.config = config
        qwenvl_config = config.framework.get("qwenvl", {})
        model_id = qwenvl_config.get("base_vlm", "")
        if not model_id:
            raise ValueError("framework.qwenvl.base_vlm must point to a Cambrian checkpoint directory.")

        self.conv_mode = qwenvl_config.get("cambrian_conv_mode", "qwen_2")
        if self.conv_mode not in conv_templates:
            raise ValueError(f"Unknown cambrian_conv_mode={self.conv_mode!r}; pick a key from cambrian.conversation.conv_templates.")

        model_name = get_model_name_from_path(model_id)
        tokenizer, model, image_processor, _context_len = load_pretrained_model(
            model_id, None, model_name, device_map=None, device="cpu",
            use_flash_attn=True,
        )
        self.tokenizer = tokenizer
        self.model = model
        self.image_processor = image_processor
        self._CAMBRIAN_IMAGE_TOKEN_INDEX = CAMBRIAN_IMAGE_TOKEN_INDEX

        # Vision towers are stored as a plain Python list (not nn.ModuleList)
        # when unfreeze_mm_vision_tower=false, so DeepSpeed won't move them to GPU.
        # Convert BEFORE .to(bfloat16) so the cast applies to vision towers too.
        vision_towers = self.model.get_model().get_vision_tower_aux_list()
        if vision_towers is not None and not isinstance(vision_towers, nn.ModuleList):
            self.model.get_model().vision_tower_aux_list = nn.ModuleList(vision_towers)

        try:
            self.model.to(dtype=torch.bfloat16)
        except Exception:
            logger.warning("Could not cast Cambrian model to bfloat16; keeping loaded dtype.")

        enable_gc = config.trainer.get("enable_gradient_checkpointing", False) if hasattr(config, "trainer") else False
        if enable_gc:
            self.model.gradient_checkpointing_enable()

        self.tokenizer.padding_side = "left"

        self._process_images = process_images
        self._tokenizer_image_token = tokenizer_image_token
        self._conv_templates = conv_templates

    def _build_prompt(self, pil_images: List[Any], user_text: str) -> str:
        from cambrian.constants import (
            DEFAULT_IMAGE_TOKEN,
            DEFAULT_IM_END_TOKEN,
            DEFAULT_IM_START_TOKEN,
        )
        if self.model.config.mm_use_im_start_end:
            qs = f"{DEFAULT_IM_START_TOKEN}{DEFAULT_IMAGE_TOKEN}{DEFAULT_IM_END_TOKEN}\n{user_text}"
        else:
            qs = f"{DEFAULT_IMAGE_TOKEN}\n{user_text}"
        conv = self._conv_templates[self.conv_mode].copy()
        conv.append_message(conv.roles[0], qs)
        conv.append_message(conv.roles[1], None)
        return conv.get_prompt()

    def _encode_and_project_batch(self, all_pil_images: List[List[Any]]) -> List[torch.Tensor]:
        """
        Batch vision encoding + mm_projector for all samples at once.
        Returns per-sample projected image features.
        """
        device = next(self.model.parameters()).device
        p_dtype = next(self.model.parameters()).dtype

        per_sample_processed = []
        per_sample_sizes = []
        per_sample_num_imgs = []

        for pil_images in all_pil_images:
            imgs, sizes = self._process_images(pil_images, self.image_processor, self.model.config)
            if isinstance(imgs, list):
                imgs = [t.to(device=device, dtype=p_dtype) for t in imgs]
            else:
                imgs = imgs.to(device=device, dtype=p_dtype)
            per_sample_processed.append(imgs)
            per_sample_sizes.append(sizes)
            per_sample_num_imgs.append(len(pil_images))

        # Flatten all images into one batch for vision tower
        flat_images = []
        for imgs in per_sample_processed:
            if isinstance(imgs, list):
                for t in imgs:
                    flat_images.append(t.flatten(0, 1) if t.dim() > 3 else t)
            else:
                flat_images.append(imgs.flatten(0, 1) if imgs.dim() > 3 else imgs)

        if len(flat_images) > 0:
            batched = torch.cat(flat_images, dim=0) if flat_images[0].dim() == 3 else torch.cat(flat_images, dim=0)
        else:
            return []

        vision_tower_aux_list = self.model.get_model().get_vision_tower_aux_list()
        with torch.no_grad():
            all_features = vision_tower_aux_list[0](batched)

        mm0 = self.model.get_model().mm_projector[0]
        all_features = all_features.to(device=mm0.weight.device, dtype=mm0.weight.dtype)
        all_features = self.model.get_model().mm_projector(all_features).to(p_dtype)

        # Split back per sample
        result = []
        offset = 0
        for n_imgs in per_sample_num_imgs:
            result.append(all_features[offset : offset + n_imgs])
            offset += n_imgs
        return result

    def _fuse_tokens_single(
        self, pil_images: List[Any], instruction: str, projected_features: torch.Tensor
    ) -> torch.Tensor:
        """
        Fuse projected vision features with text embeddings for one sample.
        Returns [1, T, D] inputs_embeds.
        """
        device = next(self.model.parameters()).device
        prompt = self._build_prompt(pil_images, instruction)
        input_ids = self._tokenizer_image_token(
            prompt, self.tokenizer, self._CAMBRIAN_IMAGE_TOKEN_INDEX, return_tensors="pt",
        ).unsqueeze(0).to(device)

        cfg = self.model.config
        si_token_len = getattr(cfg, "si_token_len", 0)
        si_side_len = int(si_token_len ** 0.5) if si_token_len > 0 else None

        n_imgs = projected_features.size(0)
        feature_side_len = int(projected_features.size(1) ** 0.5)

        if n_imgs == 1:
            feat = projected_features
            feat = feat.unflatten(1, (feature_side_len, feature_side_len)).permute(0, 3, 1, 2)
            if si_side_len and si_side_len != feature_side_len:
                feat = F.interpolate(feat.float(), size=(si_side_len, si_side_len), mode="bilinear", align_corners=False).to(feat.dtype)
            feat = feat.permute(0, 2, 3, 1)
            if not hasattr(cfg, "mm_use_im_newline_token") or cfg.mm_use_im_newline_token:
                feat = torch.cat([feat, self.model.model.image_newline[None, None, None, :].expand(*feat.size()[:2], 1, -1)], dim=2)
            image_features = feat.flatten(1, 2)
        else:
            all_feats = []
            for i in range(n_imgs):
                feat = projected_features[i : i + 1]
                feat = feat.unflatten(1, (feature_side_len, feature_side_len)).permute(0, 3, 1, 2)
                if si_side_len and si_side_len != feature_side_len:
                    feat = F.interpolate(feat.float(), size=(si_side_len, si_side_len), mode="bilinear", align_corners=False).to(feat.dtype)
                feat = feat.permute(0, 2, 3, 1)
                if not hasattr(cfg, "mm_use_im_newline_token") or cfg.mm_use_im_newline_token:
                    feat = torch.cat([feat, self.model.model.image_newline[None, None, None, :].expand(*feat.size()[:2], 1, -1)], dim=2)
                all_feats.append(feat.flatten(1, 2))
            image_features = torch.cat(all_feats, dim=1)

        new_ids = torch.where(input_ids == self._CAMBRIAN_IMAGE_TOKEN_INDEX, 0, input_ids)
        input_embeds = self.model.get_model().embed_tokens(new_ids)

        image_pos = input_ids[0].eq(self._CAMBRIAN_IMAGE_TOKEN_INDEX).nonzero(as_tuple=False).flatten().tolist()
        if len(image_pos) == 1:
            pos = image_pos[0]
            inputs_embeds = torch.cat([input_embeds[:, :pos], image_features, input_embeds[:, pos + 1:]], dim=1)
        else:
            parts = []
            prev = 0
            for idx, pos in enumerate(image_pos):
                parts.append(input_embeds[:, prev:pos])
                parts.append(all_feats[idx] if n_imgs > 1 else image_features)
                prev = pos + 1
            parts.append(input_embeds[:, prev:])
            inputs_embeds = torch.cat(parts, dim=1)

        return inputs_embeds.to(input_embeds.dtype)

    def build_qwenvl_inputs(self, images, instructions, solutions=None, **kwargs):
        assert len(images) == len(instructions), "Images and instructions must have the same length"
        samples = []
        for imgs, instruction in zip(images, instructions):
            vla_data = getattr(self.config.datasets, "vla_data", None) if hasattr(self.config, "datasets") else None
            if vla_data is not None and "CoT_prompt" in vla_data:
                cot = vla_data.get("CoT_prompt", "")
                prompt = cot.replace("{instruction}", instruction)
            else:
                prompt = instruction
            samples.append({"pil_images": imgs, "instruction": prompt})
        return {"cambrian_inputs": {"samples": samples}}

    def forward(
        self,
        cambrian_inputs: Optional[Dict[str, Any]] = None,
        input_ids: Optional[torch.LongTensor] = None,
        attention_mask: Optional[torch.Tensor] = None,
        pixel_values: Optional[torch.FloatTensor] = None,
        image_grid_thw: Optional[torch.FloatTensor] = None,
        labels: Optional[torch.LongTensor] = None,
        past_key_values: Optional[List[torch.FloatTensor]] = None,
        use_cache: Optional[bool] = None,
        output_attentions: Optional[bool] = False,
        output_hidden_states: Optional[bool] = True,
        return_dict: Optional[bool] = True,
        inputs_embeds: Optional[torch.FloatTensor] = None,
        **kwargs,
    ) -> CausalLMOutputWithPast:
        del pixel_values, image_grid_thw, input_ids, attention_mask, labels, past_key_values, inputs_embeds
        if cambrian_inputs is None:
            raise ValueError("Cambrian backbone expects keyword argument cambrian_inputs from build_qwenvl_inputs().")

        samples = cambrian_inputs["samples"]

        # Step 1: Batch vision encoding + mm_projector (GPU-heavy, now batched)
        all_pil_images = [s["pil_images"] for s in samples]
        projected_per_sample = self._encode_and_project_batch(all_pil_images)

        # Step 2: Per-sample token fusion (lightweight text embedding + concat)
        embeds_list: List[torch.Tensor] = []
        for s, proj_feat in zip(samples, projected_per_sample):
            emb = self._fuse_tokens_single(s["pil_images"], s["instruction"], proj_feat)
            embeds_list.append(emb)

        # Step 3: Pad to uniform length and batch
        max_len = max(e.size(1) for e in embeds_list)
        bsz = len(embeds_list)
        device = embeds_list[0].device
        dtype = embeds_list[0].dtype
        hidden_dim = embeds_list[0].size(-1)

        padded = torch.zeros(bsz, max_len, hidden_dim, device=device, dtype=dtype)
        attn = torch.zeros(bsz, max_len, device=device, dtype=torch.bool)
        for i, e in enumerate(embeds_list):
            t = e.size(1)
            padded[i, max_len - t : max_len, :] = e[0]
            attn[i, max_len - t : max_len] = True

        # Step 4: Single batched LLM decoder forward
        inner = self.model.model(
            inputs_embeds=padded,
            attention_mask=attn,
            use_cache=False,
            output_attentions=output_attentions,
            output_hidden_states=output_hidden_states,
            return_dict=True,
        )
        # Skip lm_head: downstream (QwenGR00T/QwenPI) only reads hidden_states,
        # never logits. The lm_head (3584×151936) is extremely expensive.
        hidden_states = inner.hidden_states
        if hidden_states is None:
            hidden_states = (inner.last_hidden_state,)
        return CausalLMOutputWithPast(
            loss=None,
            logits=None,
            past_key_values=inner.past_key_values,
            hidden_states=hidden_states,
            attentions=inner.attentions,
        )
