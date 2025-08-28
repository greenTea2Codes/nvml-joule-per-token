# joule-per-token

A simple script for measuring the energy consumption (Joules per token) of large language models during inference using NVIDIA GPUs.

## Features
- Uses `pynvml` to monitor GPU power draw.
- Calculates energy consumption per token with trapezoidal integration.
- Supports Hugging Face models.

## Requirements
- Python 3.12
- `transformers`
- `torch`
- `pynvml`

## Usage
```bash
python measure_jpt.py Qwen/Qwen3-0.6B "Hello world" results.csv
```

## Notes
- Results will vary depending on model, hardware, and inference configuration.
- Feedback and contributions welcome.

## License
MIT