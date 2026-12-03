#!/usr/bin/env python3
"""A tiny random FLUX.2 klein pipeline and its float32 reference.

    python3 tools/make_flux2_tiny.py OUTDIR [--size 64x96] [--steps 3] [--refs 0]

Writes OUTDIR in the diffusers layout of the real checkpoint (model_index.json, tokenizer/, text_encoder/,
transformer/, vae/, scheduler/) with the real classes at toy widths, then runs tools/flux2_ref.py on it and leaves
OUTDIR/ref/ref.safetensors and OUTDIR/ref/prompt_text.txt.

What is tiny and what is not (every width differs from the real model on purpose, so a hard-coded 4096, 128 or 256
anywhere in the engine shows up):
  text_encoder  Qwen3ForCausalLM, hidden 64, 30 layers (the pipeline reads layers 9, 18 and 27, so layers 28 to 30 and
                the head must not matter), GQA 4/2, head_dim 16, MLP 128, untied head, bf16 in several shards
  transformer   Flux2Transformer2DModel, 2 double + 3 single blocks, 2 heads x 32 = 64 wide, RoPE axes [8, 8, 8, 8],
                theta 2000, in_channels 32, joint_attention_dim 192 (= 3 x 64), a 64-wide timestep input, mlp_ratio 3,
                bf16 weights stored as bf16
  vae           AutoencoderKLFlux2, blocks 8/16/32/32, 4 groups, 8 latent channels (so 32 after the 2x2 patch),
                random batch-norm statistics, bf16
  tokenizer     the same toy byte-level BPE as the Z-Image fixture (Qwen specials and chat template, no downloads)
  scheduler     the real FlowMatchEulerDiscreteScheduler config (dynamic exponential shift)

Every weight is random (seeded), norm scales and the batch-norm statistics included.

Reference stack: diffusers >= 0.43 (Flux2KleinPipeline), transformers 5, torch 2.14+ (CPU), tokenizers, safetensors,
numpy, Pillow."""
import argparse
import json
import subprocess
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from make_zimage_tiny import VOCAB_SIZE, randomize, write_tokenizer  # noqa: E402

SEED = 20261203
PROMPT = "a red fox sitting in the snow, photograph"


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("outdir")
    ap.add_argument("--size", default="64x96", help="WxH of the reference picture (multiples of 16)")
    ap.add_argument("--steps", type=int, default=3)
    ap.add_argument("--refs", type=int, default=0, help="reference pictures for the editing reference (0 to 2)")
    args = ap.parse_args()
    out = Path(args.outdir)
    out.mkdir(parents=True, exist_ok=True)

    from diffusers import AutoencoderKLFlux2, Flux2Transformer2DModel
    from transformers import Qwen3Config, Qwen3ForCausalLM

    write_tokenizer(out / "tokenizer")

    te_cfg = Qwen3Config(vocab_size=VOCAB_SIZE, hidden_size=64, intermediate_size=128, num_hidden_layers=30,
                         num_attention_heads=4, num_key_value_heads=2, head_dim=16, rms_norm_eps=1e-6,
                         rope_theta=1000000.0, max_position_embeddings=1024, tie_word_embeddings=False,
                         attention_bias=False, sliding_window=None, use_sliding_window=False)
    te = Qwen3ForCausalLM(te_cfg)
    randomize(te, SEED)
    te.to(torch.bfloat16).save_pretrained(out / "text_encoder", safe_serialization=True, max_shard_size="400KB")

    tr = Flux2Transformer2DModel(patch_size=1, in_channels=32, num_layers=2, num_single_layers=3,
                                 attention_head_dim=32, num_attention_heads=2, joint_attention_dim=192,
                                 timestep_guidance_channels=64, mlp_ratio=3.0, axes_dims_rope=(8, 8, 8, 8),
                                 rope_theta=2000, eps=1e-6, guidance_embeds=False)
    randomize(tr, SEED + 1)
    tr.to(torch.bfloat16).save_pretrained(out / "transformer", safe_serialization=True, max_shard_size="300KB")

    vae = AutoencoderKLFlux2(in_channels=3, out_channels=3, down_block_types=["DownEncoderBlock2D"] * 4,
                             up_block_types=["UpDecoderBlock2D"] * 4, block_out_channels=[8, 16, 32, 32],
                             layers_per_block=2, latent_channels=8, norm_num_groups=4, act_fn="silu",
                             sample_size=64, use_quant_conv=True, use_post_quant_conv=True,
                             mid_block_add_attention=True, batch_norm_eps=1e-4, batch_norm_momentum=0.1,
                             patch_size=(2, 2))
    randomize(vae, SEED + 2)
    g = torch.Generator().manual_seed(SEED + 3)
    with torch.no_grad():   # the batch-norm statistics are buffers, not parameters: make them non-trivial too
        vae.bn.running_mean.copy_(0.5 * torch.randn(vae.bn.running_mean.shape, generator=g))
        vae.bn.running_var.copy_(0.5 + torch.rand(vae.bn.running_var.shape, generator=g))
    vae.to(torch.bfloat16).save_pretrained(out / "vae", safe_serialization=True)

    (out / "scheduler").mkdir(exist_ok=True)
    (out / "scheduler" / "scheduler_config.json").write_text(json.dumps({
        "_class_name": "FlowMatchEulerDiscreteScheduler", "_diffusers_version": "0.37.0.dev0",
        "base_image_seq_len": 256, "base_shift": 0.5, "invert_sigmas": False, "max_image_seq_len": 4096,
        "max_shift": 1.15, "num_train_timesteps": 1000, "shift": 3.0, "shift_terminal": None,
        "stochastic_sampling": False, "time_shift_type": "exponential", "use_beta_sigmas": False,
        "use_dynamic_shifting": True, "use_exponential_sigmas": False, "use_karras_sigmas": False}, indent=2),
        encoding="utf-8")
    (out / "model_index.json").write_text(json.dumps({
        "_class_name": "Flux2KleinPipeline", "_diffusers_version": "0.37.0.dev0", "is_distilled": True,
        "scheduler": ["diffusers", "FlowMatchEulerDiscreteScheduler"],
        "text_encoder": ["transformers", "Qwen3ForCausalLM"], "tokenizer": ["transformers", "Qwen2TokenizerFast"],
        "transformer": ["diffusers", "Flux2Transformer2DModel"], "vae": ["diffusers", "AutoencoderKLFlux2"]},
        indent=2), encoding="utf-8")

    here = Path(__file__).resolve().parent
    subprocess.run([sys.executable, str(here / "flux2_ref.py"), str(out), str(out / "ref"), args.size,
                    str(args.steps), PROMPT, f"--refs={args.refs}"], check=True)
    print(f"tiny FLUX.2 klein pipeline and reference in {out}")


if __name__ == "__main__":
    main()
