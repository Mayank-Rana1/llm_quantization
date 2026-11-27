#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
================================================================================
run_inference.py - Terminal Text Generation & Model Comparison CLI
================================================================================
Project: Quantization-Aware Ternary Distillation (QAT-TD)
Author:  Mayank Rana (Scholar No. 24U021026, V Semester B.Tech CSE)
Guide:   Dr. Yatendra Sahu, Assistant Professor, Dept of CSE, IIIT Bhopal

Usage:
  1. Default interactive terminal chat (Model D):
       python run_inference.py

  2. One-shot generation with a specific prompt:
       python run_inference.py --prompt "Once upon a time, a little rabbit"

  3. Choose a specific model (model_a, model_b, model_c, model_d, model_e):
       python run_inference.py --model model_d --prompt "The planets in our solar system"

  4. Run side-by-side comparison across Model A, C, and D:
       python run_inference.py --compare --prompt "Once upon a time, there was a dog named Spot"

  5. Apply strict 1.58-bit ternary weight quantization (BitNet b1.58 protocol):
       python run_inference.py --model model_d --ternary --prompt "List three primary colors"
================================================================================
"""

import os
import sys
import time
import argparse
from pathlib import Path
from typing import Dict, Any, Optional

import torch
import torch.nn as nn
from transformers import PreTrainedTokenizerFast, AutoModelForCausalLM


CHECKPOINTS_DIR = Path("checkpoints")
DEFAULT_MODEL = "model_d"

MODEL_DESCRIPTIONS = {
    "model_a": "Model A (Baseline FP16 - Standard Supervised Student)",
    "model_b": "Model B (Distilled FP16 - Teacher KD + Cross-Entropy)",
    "model_c": "Model C (Ternary QAT alone - Raw Quantization Damage)",
    "model_d": "Model D (Hero Model - KD + 1.58-Bit Ternary QAT)",
    "model_e": "Model E (Extension - XAI-KD + 1.58-Bit Ternary QAT)"
}


def hard_ternarize_model(model: nn.Module, threshold_factor: float = 0.7) -> nn.Module:
    """
    Snaps linear projection weights into strict 1.58-bit ternary states {-Delta, 0, +Delta}.
    Preserves embed_tokens and lm_head in full precision (BitNet b1.58 protocol).
    """
    with torch.no_grad():
        for name, param in model.named_parameters():
            if "weight" in name and param.dim() == 2:
                # BitNet b1.58 standard: preserve vocabulary projections in full precision
                if "embed_tokens" in name or "lm_head" in name:
                    continue
                scale = param.abs().mean().clamp_min(1e-8)
                threshold = threshold_factor * scale
                param.copy_(
                    torch.where(
                        param > threshold,
                        scale,
                        torch.where(
                            param < -threshold,
                            -scale,
                            torch.zeros_like(param)
                        )
                    )
                )
    return model


def load_model_and_tokenizer(model_key: str = "model_d", apply_ternary: bool = False, device: str = "cpu"):
    """Loads tokenizer and causal language model from checkpoints directory."""
    model_path = CHECKPOINTS_DIR / model_key
    if not model_path.exists():
        raise FileNotFoundError(f"Checkpoint directory '{model_path}' not found! Expected models in 'checkpoints/' folder.")

    tokenizer_file = model_path / "tokenizer.json"
    if not tokenizer_file.exists():
        raise FileNotFoundError(f"Tokenizer file '{tokenizer_file}' not found!")

    # 1. Fast offline tokenizer loading
    tokenizer = PreTrainedTokenizerFast(tokenizer_file=str(tokenizer_file))
    tokenizer.bos_token = "<|endoftext|>"
    tokenizer.eos_token = "<|endoftext|>"
    tokenizer.pad_token = "<|endoftext|>"

    # 2. Model loading
    model = AutoModelForCausalLM.from_pretrained(
        str(model_path),
        torch_dtype=torch.float32,
        local_files_only=True,
        low_cpu_mem_usage=True
    )

    if apply_ternary:
        print("  -> Applying strict 1.58-bit ternary discretization (BitNet b1.58)...", flush=True)
        model = hard_ternarize_model(model, threshold_factor=0.7)

    model.to(device)
    model.eval()
    return model, tokenizer


def generate_text(
    model: nn.Module,
    tokenizer: PreTrainedTokenizerFast,
    prompt: str,
    max_new_tokens: int = 50,
    temperature: float = 0.7,
    top_p: float = 0.9,
    repetition_penalty: float = 1.15,
    device: str = "cpu"
) -> Dict[str, Any]:
    """Generates text continuation with nucleus sampling and throughput measurement."""
    inputs = tokenizer(prompt, return_tensors="pt").to(device)

    start_time = time.perf_counter()
    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=True,
            temperature=temperature,
            top_p=top_p,
            repetition_penalty=repetition_penalty,
            pad_token_id=tokenizer.eos_token_id
        )
    duration = time.perf_counter() - start_time

    tokens_generated = outputs.shape[1] - inputs["input_ids"].shape[1]
    throughput = tokens_generated / max(duration, 1e-4)
    ms_per_tok = (duration / max(tokens_generated, 1)) * 1000

    generated_text = tokenizer.decode(outputs[0], skip_special_tokens=True)
    return {
        "text": generated_text,
        "tokens_generated": tokens_generated,
        "duration_sec": round(duration, 2),
        "tok_per_sec": round(throughput, 1),
        "ms_per_token": round(ms_per_tok, 1)
    }


def run_interactive(model_key: str, apply_ternary: bool, max_tokens: int, temp: float, top_p: float, device: str):
    """Runs a live interactive prompt terminal loop."""
    print("=" * 75)
    print(f"  QUANTIZATION-AWARE TERNARY DISTILLATION (QAT-TD) INTERACTIVE TERMINAL")
    print(f"  Model: {MODEL_DESCRIPTIONS.get(model_key, model_key)}")
    print(f"  Ternary Snapping: {'ENABLED (Strict 1.58-bit)' if apply_ternary else 'Standard Latent Evaluation'}")
    print(f"  Device: {device.upper()} | Type 'quit' or 'exit' to return.")
    print("=" * 75)

    print("\nLoading model weights...", flush=True)
    t0 = time.time()
    model, tokenizer = load_model_and_tokenizer(model_key, apply_ternary=apply_ternary, device=device)
    print(f"Model ready in {time.time()-t0:.2f}s!\n")

    while True:
        try:
            prompt = input("\nEnter prompt > ").strip()
        except (KeyboardInterrupt, EOFError):
            print("\nExiting.")
            break

        if not prompt:
            continue
        if prompt.lower() in ["quit", "exit", "q"]:
            print("Goodbye!")
            break

        res = generate_text(
            model=model,
            tokenizer=tokenizer,
            prompt=prompt,
            max_new_tokens=max_tokens,
            temperature=temp,
            top_p=top_p,
            device=device
        )

        print("-" * 75)
        print(res["text"])
        print("-" * 75)
        print(f"[{res['tokens_generated']} tokens generated in {res['duration_sec']}s | Speed: {res['tok_per_sec']} tok/s ({res['ms_per_token']} ms/token)]")


def run_comparison(prompt: str, max_tokens: int, temp: float, top_p: float, device: str):
    """Runs Model A, Model C, and Model D on the same prompt for side-by-side defense comparison."""
    print("=" * 80)
    print(f"  FACTORIAL MODEL COMPARISON BENCHMARK (LIVE DEMO)")
    print(f"  Prompt: \"{prompt}\"")
    print("=" * 80)

    comparison_models = ["model_a", "model_c", "model_d"]

    for m_key in comparison_models:
        desc = MODEL_DESCRIPTIONS.get(m_key, m_key)
        is_ternary = m_key in ["model_c", "model_d"]
        print(f"\n[Loading {desc}]...", flush=True)

        model, tokenizer = load_model_and_tokenizer(m_key, apply_ternary=is_ternary, device=device)
        res = generate_text(model, tokenizer, prompt, max_new_tokens=max_tokens, temperature=temp, top_p=top_p, device=device)

        print("\n" + "=" * 35 + f" {m_key.upper()} " + "=" * 35)
        print(f"Description: {desc}")
        print(f"Speed:       {res['tok_per_sec']} tok/s | Latency: {res['ms_per_token']} ms/token")
        print("-" * 80)
        print(res["text"])
        print("-" * 80)

        # Free memory between models
        del model, tokenizer
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def main():
    parser = argparse.ArgumentParser(description="QAT-TD Terminal Text Generation & Evaluation CLI")
    parser.add_argument("--model", type=str, default=DEFAULT_MODEL, choices=["model_a", "model_b", "model_c", "model_d", "model_e"],
                        help="Model checkpoint to load (default: model_d)")
    parser.add_argument("--prompt", type=str, default=None,
                        help="Text prompt for text generation. If omitted, opens interactive terminal mode.")
    parser.add_argument("--compare", action="store_true",
                        help="Run side-by-side comparison across Model A (FP16), Model C (Ternary), and Model D (KD+Ternary).")
    parser.add_argument("--ternary", action="store_true",
                        help="Apply strict 1.58-bit ternary snapping (BitNet b1.58 protocol) to linear projections.")
    parser.add_argument("--max_tokens", type=int, default=50,
                        help="Maximum new tokens to generate (default: 50)")
    parser.add_argument("--temp", type=float, default=0.7,
                        help="Sampling temperature (default: 0.7)")
    parser.add_argument("--top_p", type=float, default=0.9,
                        help="Nucleus sampling top-p (default: 0.9)")
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu",
                        help="Computation device (cpu or cuda)")

    args = parser.parse_args()

    # 1. Comparison mode
    if args.compare:
        test_prompt = args.prompt or "Once upon a time, there was a little friendly dog named Spot who"
        run_comparison(test_prompt, args.max_tokens, args.temp, args.top_p, args.device)
        return

    # 2. One-shot single prompt mode
    if args.prompt:
        print(f"\nLoading {MODEL_DESCRIPTIONS.get(args.model, args.model)}...")
        model, tokenizer = load_model_and_tokenizer(args.model, apply_ternary=args.ternary, device=args.device)
        print(f"Prompt: \"{args.prompt}\"\n")
        res = generate_text(model, tokenizer, args.prompt, max_new_tokens=args.max_tokens, temperature=args.temp, top_p=args.top_p, device=args.device)
        print("=" * 75)
        print(res["text"])
        print("=" * 75)
        print(f"[{res['tokens_generated']} tokens | {res['duration_sec']}s | {res['tok_per_sec']} tok/s ({res['ms_per_token']} ms/token)]\n")
        return

    # 3. Interactive terminal chat mode
    run_interactive(args.model, args.ternary, args.max_tokens, args.temp, args.top_p, args.device)


if __name__ == "__main__":
    main()
