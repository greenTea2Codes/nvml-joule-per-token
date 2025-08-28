import argparse
import csv
import math
import os
import time
from dataclasses import dataclass
from typing import List, Optional, Tuple
from datetime import datetime

import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

try:
    import pynvml
    NVML_AVAILABLE = True
except Exception:
    NVML_AVAILABLE = False


# ----------------------------- Power metering ----------------------------- #

@dataclass
class PowerSample:
    t_sec: float
    watts: float


class NVMLPowerMeter:
    """Polls NVML power draw (Watts) and integrates to Joules."""
    def __init__(self, gpu_indices: Optional[List[int]] = None, interval_sec: float = 0.05):
        if not NVML_AVAILABLE:
            raise RuntimeError("pynvml is not available. Install with `pip install pynvml`.")
        pynvml.nvmlInit()
        self.device_count = pynvml.nvmlDeviceGetCount()
        if gpu_indices is None:
            gpu_indices = list(range(self.device_count))
        self.gpu_indices = [i for i in gpu_indices if 0 <= i < self.device_count]
        if not self.gpu_indices:
            raise RuntimeError("No valid GPU indices to measure.")
        self.interval = interval_sec
        self._running = False
        self._samples: List[PowerSample] = []

    def _read_total_watts(self) -> float:
        total_w = 0.0
        for idx in self.gpu_indices:
            handle = pynvml.nvmlDeviceGetHandleByIndex(idx)
            # NVML returns milliwatts; convert to Watts.
            mw = pynvml.nvmlDeviceGetPowerUsage(handle)
            total_w += mw / 1000.0
        return total_w

    def start(self):
        self._samples.clear()
        self._running = True
        t0 = time.perf_counter()

        def loop():
            while self._running:
                t = time.perf_counter() - t0
                try:
                    w = self._read_total_watts()
                except Exception:
                    w = float("nan")
                self._samples.append(PowerSample(t, w))
                time.sleep(self.interval)

        import threading
        self._thread = threading.Thread(target=loop, daemon=True)
        self._thread.start()
        self._t0 = t0

    def stop(self):
        if not self._running:
            return
        self._running = False
        self._thread.join()

    def summarize(self) -> Tuple[float, float, float]:
        """Returns (energy_joules, avg_power_w, max_power_w)."""
        if len(self._samples) < 2:
            return float("nan"), float("nan"), float("nan")

        # Trapezoidal integration over (t, w)
        energy_j = 0.0
        max_w = -math.inf
        for i in range(1, len(self._samples)):
            t0, w0 = self._samples[i - 1].t_sec, self._samples[i - 1].watts
            t1, w1 = self._samples[i].t_sec, self._samples[i].watts
            if math.isnan(w0) or math.isnan(w1):
                continue
            dt = t1 - t0
            energy_j += 0.5 * (w0 + w1) * dt
            if w1 > max_w:
                max_w = w1

        total_time = self._samples[-1].t_sec - self._samples[0].t_sec
        avg_power = energy_j / total_time if total_time > 0 else float("nan")
        return energy_j, avg_power, max_w if max_w != -math.inf else float("nan")


# ----------------------------- CLI & Main ----------------------------- #

def parse_arguments():
    parser = argparse.ArgumentParser(description="Measure Joule per token of a given HF model.")
    parser.add_argument("model_id", help="Huggingface model id, e.g., Qwen/Qwen3-0.6B")
    parser.add_argument("user_prompt", help="Provide a prompt for the LLM to response")
    parser.add_argument("output_file", help="The output path of observed results (CSV)")
    parser.add_argument("--max_output_tokens", type=int,
                        help="Set max output tokens, default 100 tokens")
    parser.add_argument("--do_sample", action="store_true",
                        help="Enable stochastic sampling. Default: greedy (deterministic).")
    parser.add_argument("--temperature", type=float, default=0.7, help="Sampling temperature (default 0.7)")
    parser.add_argument("--top_p", type=float, default=0.95, help="Top-p nucleus sampling (default 0.95)")
    parser.add_argument("--gpu_indices", type=str, default=None,
                        help="Comma-separated GPU indices to measure (default: all available)")
    parser.add_argument("--poll_interval", type=float, default=0.05,
                        help="Power polling interval in seconds (default 0.05)")
    parser.add_argument("--no_kv_cache", action="store_true",
                        help="Disable use_cache during generation (for experimentation)")
    return parser.parse_args()


def ensure_parent_dir(path: str):
    d = os.path.dirname(os.path.abspath(path))
    if d and not os.path.exists(d):
        os.makedirs(d, exist_ok=True)


def main():
    print("Start measuring energy consumption by token of a given LLM!")
    args = parse_arguments()
    hf_model_id = args.model_id
    max_output_tokens = args.max_output_tokens
    output_file = args.output_file

    print(f"Loading tokenizer: {hf_model_id}")
    tokenizer = AutoTokenizer.from_pretrained(hf_model_id)
    model_max_length = tokenizer.model_max_length
    model_max_output = 100

    if max_output_tokens is not None and max_output_tokens >= model_max_length:
        raise ValueError(
            f"--max_output_tokens ({max_output_tokens}) must be < model max length ({model_max_length})."
        )
    if max_output_tokens is not None and max_output_tokens < model_max_length:
        model_max_output = max_output_tokens

    # Load model
    print(f"Loading model: {hf_model_id}")
    model = AutoModelForCausalLM.from_pretrained(
        hf_model_id,
        device_map="auto"
    )    

    # Prepare inputs
    user_prompt = args.user_prompt
    input_ids = tokenizer(user_prompt, return_tensors="pt").input_ids
    # Move input to first device of model (best effort)
    first_device = next(model.parameters()).device
    input_ids = input_ids.to(first_device)
    attention_mask = tokenizer(user_prompt, return_tensors="pt").attention_mask.to(first_device)

    # Optional: warm-up to avoid including one-time graph builds in measurement
    with torch.inference_mode():
        _ = model.generate(input_ids, attention_mask=attention_mask, max_new_tokens=1, use_cache=not args.no_kv_cache)

    # Set up the joule measurement environment
    gpu_indices = None
    if args.gpu_indices:
        try:
            gpu_indices = [int(x) for x in args.gpu_indices.split(",")]
        except Exception:
            raise ValueError("--gpu_indices must be a comma-separated list of integers, e.g., 0,1")

    power_meter = None
    if NVML_AVAILABLE and torch.cuda.is_available():
        try:
            power_meter = NVMLPowerMeter(gpu_indices=gpu_indices, interval_sec=args.poll_interval)
        except Exception as e:
            print(f"[WARN] NVML power meter not available ({e}). Energy metrics will be NaN.")
            power_meter = None
    else:
        print("[WARN] NVML not available or CUDA not detected. Energy metrics will be NaN.")

    # Generate & measure
    print("Use the user_prompt to ask the LLM to generate a response")
    start_time = time.perf_counter()
    if power_meter:
        power_meter.start()

    with torch.inference_mode():
        gen_ids = model.generate(
            input_ids,
            attention_mask=attention_mask,
            max_new_tokens=model_max_output,
            do_sample=args.do_sample,
            temperature=args.temperature,
            top_p=args.top_p,
            use_cache=not args.no_kv_cache,
        )        

    if power_meter:
        power_meter.stop()
    end_time = time.perf_counter()

    # Decode and token accounting
    generated_text = tokenizer.decode(gen_ids[0], skip_special_tokens=True)
    total_ids = gen_ids[0]
    input_len = input_ids.shape[-1]
    total_len = total_ids.shape[-1]
    output_len = max(total_len - input_len, 0)

    # Summarize power / energy
    if power_meter:
        energy_joules, avg_power_w, max_power_w = power_meter.summarize()
    else:
        energy_joules, avg_power_w, max_power_w = float("nan"), float("nan"), float("nan")

    elapsed_s = end_time - start_time
    j_per_token = (energy_joules / output_len) if (output_len > 0 and not math.isnan(energy_joules)) else float("nan")

    # Display generated response and Joule by token
    print("\n--- Generation Output ---")
    print(generated_text)
    print("\n--- Metrics ---")
    print(f"Model: {hf_model_id}")
    print(f"Prompt tokens: {input_len}")
    print(f"Output tokens: {output_len}")
    print(f"Total tokens:  {total_len}")
    print(f"Time (s):      {elapsed_s:.4f}")
    print(f"Energy (J):    {energy_joules if not math.isnan(energy_joules) else 'NaN'}")
    print(f"Avg Power (W): {avg_power_w if not math.isnan(avg_power_w) else 'NaN'}")
    print(f"Max Power (W): {max_power_w if not math.isnan(max_power_w) else 'NaN'}")
    print(f"J / token:     {j_per_token if not math.isnan(j_per_token) else 'NaN'}")

    # Write CSV
    ensure_parent_dir(output_file)
    write_header = not os.path.exists(output_file) or os.path.getsize(output_file) == 0
    with open(output_file, "a", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        if write_header:
            writer.writerow([
                "model_id", "prompt_tokens", "output_tokens", "total_tokens",
                "time_s", "energy_joules", "avg_power_w", "max_power_w", "joule_per_output_token", "do_sample",
                "temperature", "top_p", "max_new_tokens", "kv_cache_enabled", "gpu_indices", "poll_interval_s", "user_prompt", "created_at"
            ])
        created_at = datetime.now().isoformat(timespec="seconds")
        writer.writerow([
            hf_model_id,
            input_len,
            output_len,
            total_len,
            f"{elapsed_s:.6f}",
            f"{energy_joules:.6f}" if not math.isnan(energy_joules) else "NaN",
            f"{avg_power_w:.6f}" if not math.isnan(avg_power_w) else "NaN",
            f"{max_power_w:.6f}" if not math.isnan(max_power_w) else "NaN",
            f"{j_per_token:.9f}" if not math.isnan(j_per_token) else "NaN",
            args.do_sample,
            args.temperature,
            args.top_p,
            model_max_output,
            (not args.no_kv_cache),
            ",".join(map(str, power_meter.gpu_indices)) if power_meter else "",
            args.poll_interval,
            user_prompt,
            created_at
        ])


if __name__ == "__main__":
    main()
