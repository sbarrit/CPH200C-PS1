"""Modal app exposing Qwen 2.5 7B Instruct on an A10G GPU.

Deploy once with `modal deploy code/cph200c/modal_llm.py`, then call
`generate.remote(prompt)` from any local script that has Modal installed
and authenticated.
"""

from __future__ import annotations

import modal

APP_NAME = "cph200c-llm"
MODEL_REPO = "Qwen/Qwen2.5-7B-Instruct"
MODEL_REVISION = "main"
GPU_TYPE = "A10G"
TIMEOUT_SECONDS = 60 * 30

image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install(
        "vllm==0.6.3.post1",
        "transformers>=4.45,<4.50",
        "huggingface_hub>=0.25",
    )
    .env({"HF_HUB_ENABLE_HF_TRANSFER": "0"})
)

weights_volume = modal.Volume.from_name("cph200c-hf-cache", create_if_missing=True)
CACHE_DIR = "/cache"

app = modal.App(APP_NAME)


@app.cls(
    gpu=GPU_TYPE,
    image=image,
    volumes={CACHE_DIR: weights_volume},
    timeout=TIMEOUT_SECONDS,
    scaledown_window=120,
)
class Qwen:
    @modal.enter()
    def load(self) -> None:
        import os

        os.environ["HF_HOME"] = CACHE_DIR
        os.environ["HUGGINGFACE_HUB_CACHE"] = CACHE_DIR

        from vllm import LLM, SamplingParams

        self.llm = LLM(
            model=MODEL_REPO,
            revision=MODEL_REVISION,
            download_dir=CACHE_DIR,
            dtype="float16",
            gpu_memory_utilization=0.85,
            max_model_len=2048,
        )
        self.sampling_params_cls = SamplingParams

    @modal.method()
    def generate(self, prompt: str, max_tokens: int = 64, temperature: float = 0.0) -> dict:
        from time import perf_counter

        params = self.sampling_params_cls(
            temperature=temperature,
            max_tokens=max_tokens,
            top_p=1.0,
        )
        chat = [{"role": "user", "content": prompt}]
        tokenizer = self.llm.get_tokenizer()
        rendered = tokenizer.apply_chat_template(chat, tokenize=False, add_generation_prompt=True)

        start = perf_counter()
        outputs = self.llm.generate([rendered], sampling_params=params, use_tqdm=False)
        elapsed = perf_counter() - start

        text = outputs[0].outputs[0].text if outputs and outputs[0].outputs else ""
        return {
            "response_text": text,
            "model_version": MODEL_REPO,
            "latency_seconds": elapsed,
            "usage_metadata": {
                "prompt_token_count": len(outputs[0].prompt_token_ids) if outputs else 0,
                "candidates_token_count": len(outputs[0].outputs[0].token_ids) if outputs else 0,
            },
        }


@app.local_entrypoint()
def probe() -> None:
    qwen = Qwen()
    samples = [
        'Reply only with this JSON: {"prediction": 1, "confidence": 0.5}',
        ('Predict 30-day readmission for a 75-year-old woman with diabetes, HbA1c >8, '
         '12 medications, 5-day stay, 2 prior inpatient visits. '
         'Return only JSON: {"prediction": 0 or 1, "confidence": number from 0 to 1}.'),
    ]
    for index, prompt in enumerate(samples, start=1):
        result = qwen.generate.remote(prompt, max_tokens=128)
        print(f"--- probe {index} ---")
        print(f"latency={result['latency_seconds']:.2f}s tokens={result['usage_metadata']}")
        print(f"text={result['response_text']!r}")
        print()
