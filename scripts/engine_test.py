"""Step 0.2: a LoRA-enabled engine with the class-L, library-64 settings starts and generates."""
import os, time
os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"
os.environ["VLLM_NO_USAGE_STATS"] = "1"
from vllm import LLM, SamplingParams

t = time.perf_counter()
llm = LLM("Qwen/Qwen2.5-1.5B-Instruct", enable_lora=True, max_lora_rank=64, max_loras=16, max_cpu_loras=64,
          enforce_eager=True, dtype="bfloat16", max_num_seqs=16, enable_prefix_caching=False)
print(f"engine started in {time.perf_counter() - t:.0f} s")
out = llm.generate(["Explain how a computer cache works."], SamplingParams(max_tokens=16, ignore_eos=True))
print("generated:", repr(out[0].outputs[0].text), "|", len(out[0].outputs[0].token_ids), "tokens")
