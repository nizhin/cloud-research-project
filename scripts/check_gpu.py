import sys, warnings
warnings.simplefilter("always")
import torch, vllm, sklearn
print("python", sys.version.split()[0], "| vllm", vllm.__version__, "| torch", torch.__version__,
      "| cuda", torch.version.cuda, "| sklearn", sklearn.__version__)
print("device", torch.cuda.get_device_name(0), torch.cuda.get_device_capability(0))
print("arch list", torch.cuda.get_arch_list())
x = torch.randn(1024, 1024, device="cuda", dtype=torch.bfloat16)
print("bf16 matmul ok:", (x @ x).float().abs().mean().item() > 0)
