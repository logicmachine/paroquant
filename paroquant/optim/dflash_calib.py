from __future__ import annotations

from pathlib import Path
from typing import Literal

import torch
import torch.nn as nn

from .util import DiskCachedBatches, logger


def _apply_block_mask(input_ids: torch.Tensor, mask_token_id: int, block_size: int) -> torch.Tensor:
    masked = input_ids.clone()
    T = input_ids.shape[1]
    for start in range(0, T, block_size):
        end = min(start + block_size, T)
        if end - start > 1:
            masked[:, start + 1 : end] = mask_token_id
    return masked


def _apply_random_mask(input_ids: torch.Tensor, mask_token_id: int) -> torch.Tensor:
    rng = torch.Generator(device=input_ids.device)
    rng.manual_seed(42)
    mask = torch.rand(input_ids.shape, generator=rng, device=input_ids.device) < 0.5
    masked = input_ids.clone()
    masked[mask] = mask_token_id
    return masked


@torch.no_grad()
def build_dflash_calibration_batches(
    target: nn.Module,
    samples: torch.Tensor,  # (N, T) stacked token ids on CPU
    *,
    target_layer_ids: list[int],
    mask_token_id: int,
    block_size: int,
    noise_mask: Literal["none", "block", "random"] = "block",
    device: torch.device | str,
    target_dtype: torch.dtype = torch.bfloat16,
    batch_size: int,
    cache_dir: Path | None = None,
) -> dict:
    """
    Run target model on calibration samples and produce DFlash inputs:
      target_hidden_raw_batches : (B, T, num_layers * hidden_size)  fp16
      noise_embedding_batches   : (B, T, hidden_size)               fp16
      position_ids_batches      : (B, T)                            long on CPU
      attention_mask_batches    : [None]  (DFlash attention is non-causal)

    target_hidden_raw uses UNMASKED input_ids; noise_embedding uses MASKED input_ids.

    If cache_dir is provided, target_hidden_raw and noise_embedding are written to disk
    one batch at a time (DiskCachedBatches), keeping host RAM usage to a single batch.
    Otherwise they are accumulated as lists in CPU RAM.
    """
    target = target.to(device).to(target_dtype)
    target.eval()
    embed_tokens = target.get_input_embeddings()

    N, T = samples.shape
    # Truncate to multiple of batch_size so all batches are equal-sized.
    n_complete = (N // batch_size) * batch_size
    if n_complete < N:
        logger.info(f"Truncating {N} samples to {n_complete} to ensure equal batch sizes.")
    samples = samples[:n_complete]

    if cache_dir is not None:
        target_hidden_raw_batches: list[torch.Tensor] | DiskCachedBatches = DiskCachedBatches(cache_dir / "target_hidden_raw")
        noise_embedding_batches: list[torch.Tensor] | DiskCachedBatches = DiskCachedBatches(cache_dir / "noise_embedding")
    else:
        target_hidden_raw_batches = []
        noise_embedding_batches = []
    position_ids_batches: list[torch.Tensor] = []

    n_batches = n_complete // batch_size
    logger.info(f"Building DFlash calibration: {n_complete} samples, {n_batches} batches of {batch_size}, seqlen={T}")

    for i in range(n_batches):
        batch_ids = samples[i * batch_size : (i + 1) * batch_size].to(device)  # (B, T)

        out = target(input_ids=batch_ids, output_hidden_states=True, use_cache=False)
        # out.hidden_states: tuple length num_layers+1; index 0 = embed output
        offset = 1
        selected = [out.hidden_states[lid + offset] for lid in target_layer_ids]
        target_hidden_raw = torch.cat(selected, dim=-1)  # (B, T, num_layers*H)
        target_hidden_raw_batches.append(target_hidden_raw.cpu().to(torch.float16))

        if noise_mask == "block":
            masked_ids = _apply_block_mask(batch_ids, mask_token_id, block_size)
        elif noise_mask == "random":
            masked_ids = _apply_random_mask(batch_ids, mask_token_id)
        else:
            masked_ids = batch_ids

        noise_emb = embed_tokens(masked_ids).to(torch.float16)  # (B, T, H)
        noise_embedding_batches.append(noise_emb.cpu())

        # Cover both ctx side (target_hidden, T tokens) and noise side (noise_embedding, T tokens).
        # The rotary embedding is applied to k which is cat([k_ctx, k_noise]) of total length 2T.
        pos_ids = torch.arange(2 * T, device="cpu", dtype=torch.long).unsqueeze(0).expand(batch_ids.shape[0], -1)
        position_ids_batches.append(pos_ids)

        del out, selected, target_hidden_raw, noise_emb, batch_ids
        torch.cuda.empty_cache()

    return {
        "target_hidden_raw_batches": target_hidden_raw_batches,
        "noise_embedding_batches": noise_embedding_batches,
        "position_ids_batches": position_ids_batches,
        "attention_mask_batches": [None] * n_batches,
    }
