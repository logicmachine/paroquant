from __future__ import annotations

import gc
import logging
import math
import random
import warnings
from pathlib import Path
from typing import Iterable, Literal, TypeVar

import torch
import torch.nn as nn
from datasets import load_dataset
from tqdm import tqdm
from transformers import AutoModel, AutoModelForCausalLM, AutoModelForImageTextToText, AutoTokenizer, AutoConfig
from contextlib import suppress


def get_blocks(model: nn.Module) -> nn.ModuleList:
    # DFlashDraftModel exposes .layers directly at the top level (no .model wrapper)
    if type(model).__name__ == "DFlashDraftModel":
        return model.layers

    if hasattr(model, "model") and hasattr(model.model, "language_model"):
        model = model.model.language_model
    elif hasattr(model, "model"):
        model = model.model

    if hasattr(model, "layers"):
        return model.layers

    raise NotImplementedError(type(model))


_Linear_T = TypeVar("Linear", bound=nn.Module)


def get_named_linears(module: nn.Module, subclass: type[_Linear_T] = nn.Linear) -> dict[str, _Linear_T]:
    return {name: m for name, m in module.named_modules() if isinstance(m, subclass)}


def get_module_by_name(module, module_name):
    for name, m in module.named_modules():
        if name == module_name:
            return m
    return None


def set_module_by_name(layer, name, new_module):
    levels = name.split(".")
    if len(levels) > 1:
        mod_ = layer
        for l_idx in range(len(levels) - 1):
            if levels[l_idx].isdigit():
                mod_ = mod_[int(levels[l_idx])]
            else:
                mod_ = getattr(mod_, levels[l_idx])
        setattr(mod_, levels[-1], new_module)
    else:
        setattr(layer, name, new_module)


def load_model(
    model_path: str,
    device_map: str | None = None,
    dtype=torch.float32,
    *,
    model_kind: Literal["causal_lm", "image_text_to_text", "dflash_draft"] = "causal_lm",
    **kwargs,
) -> nn.Module:
    if model_kind == "dflash_draft":
        return AutoModel.from_pretrained(model_path, device_map=device_map, dtype=dtype, trust_remote_code=True, **kwargs)
    if model_kind == "image_text_to_text":
        try:
            return AutoModelForImageTextToText.from_pretrained(model_path, device_map=device_map, dtype=dtype, **kwargs)
        except (ValueError, KeyError):
            pass
    return AutoModelForCausalLM.from_pretrained(model_path, device_map=device_map, dtype=dtype, **kwargs)


def load_tokenizer(model_path: str, **kwargs) -> AutoTokenizer:
    tokenizer = AutoTokenizer.from_pretrained(model_path, **kwargs)
    tokenizer.pad_token = tokenizer.eos_token
    return tokenizer


def move_embed(model, device):
    if hasattr(model, "model") and hasattr(model.model, "language_model"):
        # AutoModelForCausalLM returns Gemma4ForConditionalGeneration for Gemma 4. Need to unwrap.
        model = model.model.language_model
    elif hasattr(model, "model"):
        model = model.model
    else:
        raise NotImplementedError(type(model))

    if hasattr(model, "embed_tokens"):
        model.embed_tokens = model.embed_tokens.to(device)

    if hasattr(model, "rotary_emb"):
        model.rotary_emb = model.rotary_emb.to(device)


def move_dflash_aux(model: nn.Module, device) -> None:
    """Move DFlashDraftModel top-level modules (fc, hidden_norm, norm, rotary_emb) to device."""
    for attr in ("fc", "hidden_norm", "norm", "rotary_emb"):
        if hasattr(model, attr):
            setattr(model, attr, getattr(model, attr).to(device))


def empty_cache():
    gc.collect()
    torch.cuda.empty_cache()


def get_mixed_calib_dataset(
    datasets: list[str],
    *,
    tokenizer,
    n_samples: int,
    block_size: int,
    seed: int,
    split: str,
) -> list[torch.Tensor]:
    per_dataset_len = n_samples // len(datasets)
    results = []
    for i, dataset in enumerate(datasets):
        dataset_samples = per_dataset_len if i < len(datasets) - 1 else n_samples - len(results)
        results.extend(
            get_calib_dataset(
                data=dataset,
                tokenizer=tokenizer,
                n_samples=dataset_samples,
                block_size=block_size,
                seed=seed,
                split=split,
            )
        )
    assert len(results) == n_samples, f"Expected {n_samples} samples, got {len(results)}"

    rand = random.Random(seed)
    rand.shuffle(results)

    return results


# Adapted from awq-llm
def get_calib_dataset(
    data="pileval",
    *,
    tokenizer,
    n_samples: int,
    block_size: int,
    seed: int,
    split: str,
) -> list[torch.Tensor]:
    if data == "pileval":
        if split != "validation":
            warnings.warn("The split argument is ignored when data is 'pileval'.")
        dataset = load_dataset("mit-han-lab/pile-val-backup", split="validation")
        dataset = dataset.shuffle(seed=seed)
    elif data == "wikitext2":
        dataset = load_dataset("wikitext", "wikitext-2-raw-v1", split=split)
        dataset = dataset.shuffle(seed=seed)
    elif data == "c4":
        if split == "train":
            dataset = load_dataset(
                "allenai/c4",
                data_files={"train": "en/c4-train.00000-of-01024.json.gz"},
                split=split,
            )
        elif split == "validation":
            dataset = load_dataset(
                "allenai/c4",
                data_files={"validation": "en/c4-validation.00001-of-00008.json.gz"},
                split=split,
            )
        dataset = dataset.shuffle(seed=seed)
    elif data == "redpajama":
        test_split, val_split = 0.2, 0.1
        dataset = load_dataset(
            "liang2kl/RedPajama-Data-1T-Sample-Backup",
            split="train",
            trust_remote_code=True,
        )
        dataset = dataset.shuffle(seed=seed)
        test_size = int(len(dataset) * test_split)
        val_size = int(len(dataset) * val_split)
        train_size = len(dataset) - test_size - val_size
        if split == "test":
            dataset = dataset.select(range(len(dataset) - test_size, len(dataset)))
        elif split == "validation":
            dataset = dataset.select(range(len(dataset) - test_size - val_size, len(dataset) - test_size))
        elif split == "train":
            dataset = dataset.select(range(0, train_size))
        else:
            raise ValueError(f"Invalid split: {split}")
    else:
        raise NotImplementedError

    samples = []
    total_len = 0
    for row in dataset:
        line = row["text"]
        line = line.strip()
        line_encoded = tokenizer.encode(line)
        if len(line_encoded) > block_size:
            continue
        sample = torch.tensor([line_encoded])
        if sample.numel() == 0:
            continue
        samples.append(sample)
        total_len += len(line_encoded)
        if total_len >= n_samples * block_size:
            break
    samples = torch.cat(samples, dim=1).squeeze(0)
    n_split = min(samples.shape[0] // block_size, n_samples)

    return [samples[i * block_size : (i + 1) * block_size] for i in range(n_split)]


@torch.no_grad()
def catch_first_layer_input_and_all_layer_kwargs(
    model: nn.Module,
    layers: nn.ModuleList,
    samples: torch.Tensor,
    batch_size: int | None,
) -> tuple[torch.Tensor, list[dict]]:
    kwargs_list: list[dict] = [{} for _ in range(len(layers))]
    batched = batch_size is not None
    inps: list[torch.Tensor] = []

    class Catcher(nn.Module):

        def __init__(self, module, layer_idx):
            super().__init__()
            # Bypass __setattr__ of nn.Module
            object.__setattr__(self, "module", module)
            object.__setattr__(self, "layer_idx", layer_idx)

        def forward(self, inp, *args, **kwargs):
            # We only capture the first input.
            if self.layer_idx == 0:
                inps.append(inp)

            # Capture kwargs for all layers.
            layer_kwargs = kwargs_list[self.layer_idx]
            if len(layer_kwargs) == 0:
                layer_kwargs.update(kwargs)
                layer_kwargs.pop("use_cache", None)
                layer_kwargs.pop("past_key_value", None)
                layer_kwargs.pop("past_key_values", None)

            # Gemma 4 has an extra `per_layer_input` arg. Ignore it since it's only for multimodal tokens.
            if len(args) > 0:
                warnings.warn(f"Silently ignoring additional positional arguments in layer forward: {args}.")

            if self.layer_idx == len(layers) - 1:
                raise ValueError

            # Return a dummy output
            return torch.empty_like(inp)

        def __getattr__(self, name):
            return getattr(self.module, name)

    for layer_idx, layer in enumerate(layers):
        layers[layer_idx] = Catcher(layer, layer_idx)

    batch_size = samples.shape[0] if not batched or batch_size <= 0 else batch_size
    num_batches = samples.shape[0] // batch_size
    samples_batch = samples.chunk(num_batches)
    for samples in samples_batch:
        with suppress(ValueError):
            model(samples.to(next(model.parameters()).device))

    for layer_idx, layer in enumerate(layers):
        layers[layer_idx] = layer.module

    if not batched:
        inps = inps[0]

    return inps, kwargs_list


@torch.no_grad()
def catch_first_layer_input_for_dflash(
    draft: nn.Module,
    layers: nn.ModuleList,
    *,
    target_hidden_raw_batches: Iterable[torch.Tensor],
    noise_embedding_batches: Iterable[torch.Tensor],
    position_ids_batches: Iterable[torch.Tensor],
    attention_mask_batches: Iterable[torch.Tensor | None],
    device: str | torch.device,
) -> tuple[list[torch.Tensor], list[torch.Tensor], dict]:
    """
    Capture layer-0 inputs by temporarily replacing layers[0] with a catcher.

    Returns:
        h_in_batches      : list of hidden_states tensors on CPU (noise side)
        th_in_batches     : list of compressed target_hidden tensors on CPU
        shared_kwargs     : dict with position_embeddings etc. (from first batch, broadcast-safe)
    """
    h_in_batches: list[torch.Tensor] = []
    th_in_batches: list[torch.Tensor] = []
    captured_kwargs: dict = {}

    class _DFlashCatcher(nn.Module):
        def __init__(self, module):
            super().__init__()
            object.__setattr__(self, "module", module)

        def forward(self, target_hidden=None, hidden_states=None, **kwargs):
            h_in_batches.append(hidden_states.cpu())
            th_in_batches.append(target_hidden.cpu())
            if not captured_kwargs:
                for k, v in kwargs.items():
                    if k not in ("past_key_value", "past_key_values", "use_cache"):
                        captured_kwargs[k] = v
            raise ValueError  # stop the forward pass

        def __getattr__(self, name: str):
            return getattr(self.module, name)

    original_layer = layers[0]
    layers[0] = _DFlashCatcher(original_layer)
    draft_dtype = next(draft.parameters()).dtype

    try:
        for raw, noise_emb, pos_ids, attn_mask in zip(
            target_hidden_raw_batches, noise_embedding_batches, position_ids_batches, attention_mask_batches
        ):
            raw = raw.to(device).to(draft_dtype)
            noise_emb = noise_emb.to(device).to(draft_dtype)
            pos_ids = pos_ids.to(device)
            with suppress(ValueError):
                draft(
                    position_ids=pos_ids,
                    attention_mask=attn_mask,
                    noise_embedding=noise_emb,
                    target_hidden=raw,
                    use_cache=False,
                )
    finally:
        layers[0] = original_layer

    return h_in_batches, th_in_batches, captured_kwargs


class CachedTensorShards:
    def __init__(
        self,
        batches: list[torch.Tensor],
        num_shards: int,
        *,
        target_device: torch.device,
        offload_device: torch.device = torch.device("cpu"),
    ):
        assert len(batches) % num_shards == 0
        if batches[0].device != offload_device:
            self.batches = [b.to(offload_device) for b in batches]
        else:
            self.batches = batches
        self.num_shards = num_shards
        self.current_shard: int = None
        self.cached_shard: list[torch.Tensor] = None
        self.target_device = target_device

    def _switch_shard(self, shard_index: int) -> None:
        if self.current_shard == shard_index:
            return
        self.current_shard = shard_index
        start, end = self._get_shard_range(shard_index)
        # Load new shard before releasing old one to avoid a transient VRAM drop.
        new_shard = [b.to(self.target_device) for b in self.batches[start:end]]
        self.cached_shard = new_shard

    def _get_shard_range(self, index: int) -> tuple[int, int]:
        if self.num_shards == 1:
            return 0, len(self.batches)
        shard_size = len(self.batches) // self.num_shards
        start = shard_size * index
        if index == self.num_shards - 1:
            end = len(self.batches)
        else:
            end = shard_size * (index + 1)
        return start, end

    def __getitem__(self, index: int) -> torch.Tensor:
        shard_len = len(self.batches) // self.num_shards
        shard_index = index // shard_len
        if self.current_shard != shard_index:
            self._switch_shard(shard_index)
        offset = index % shard_len
        return self.cached_shard[offset]

    def __iter__(self) -> "Iterator":
        return self.Iterator(self)

    def __len__(self) -> int:
        return len(self.batches)

    class Iterator:
        def __init__(self, batches: "CachedTensorShards"):
            self.batches = batches
            self.current_index = 0

        def __iter__(self):
            return self

        def __next__(self) -> torch.Tensor:
            if self.current_index >= len(self.batches):
                raise StopIteration
            result = self.batches[self.current_index]
            self.current_index += 1
            return result

        def __len__(self) -> int:
            return len(self.batches)


class DiskCachedBatches:
    """Disk-backed batch storage. Each tensor is written to disk immediately on append,
    so host RAM never holds more than one batch at a time during iteration."""

    def __init__(self, cache_dir: Path) -> None:
        cache_dir.mkdir(parents=True, exist_ok=True)
        self._cache_dir = cache_dir
        self._paths: list[Path] = []

    def append(self, tensor: torch.Tensor) -> None:
        path = self._cache_dir / f"{len(self._paths):06d}.pt"
        torch.save(tensor.cpu(), path)
        self._paths.append(path)

    def __len__(self) -> int:
        return len(self._paths)

    def __getitem__(self, index: int) -> torch.Tensor:
        return torch.load(self._paths[index], weights_only=True)

    def __iter__(self):
        for path in self._paths:
            yield torch.load(path, weights_only=True)

    def cleanup(self) -> None:
        for path in self._paths:
            path.unlink(missing_ok=True)
        self._paths.clear()


class CosineAnnealingParam:
    def __init__(self, start_value: float, end_value: float, T_max: int):
        """
        Args:
            start_value (float): The initial value (equivalent to eta_max).
            end_value (float): The final value (equivalent to eta_min).
            T_max (int): Maximum number of steps.
        """
        self.start_value = start_value
        self.end_value = end_value
        self.T_max = T_max
        self._step = -1

    def step(self) -> float:
        self._step += 1

        if self._step >= self.T_max:
            return self.end_value

        cos_val = math.cos(math.pi * self._step / self.T_max)
        return self.end_value + (self.start_value - self.end_value) * (1 + cos_val) / 2


class TqdmLoggingHandler(logging.Handler):
    def __init__(self, level=logging.NOTSET):
        super().__init__(level)

    def emit(self, record):
        try:
            msg = self.format(record)
            tqdm.write(msg)
            self.flush()
        except Exception:
            self.handleError(record)


def get_logger(name: str) -> logging.Logger:
    logger = logging.getLogger(name)
    logger.setLevel(logging.INFO)

    handler = TqdmLoggingHandler()
    formatter = logging.Formatter("%(asctime)s - %(levelname)s - %(message)s")
    handler.setFormatter(formatter)

    logger.addHandler(handler)
    return logger


logger = get_logger("ParoQuant")
