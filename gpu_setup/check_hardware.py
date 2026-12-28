"""Step 5: Hardware & GPU Setup Diagnostics for Navin AI."""

import json
import os
import platform
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from config import CPU_MINI_CONFIG, GPU_STANDARD_CONFIG


def check_hardware() -> dict:
    info = {
        "os": platform.platform(),
        "python": platform.python_version(),
        "cpu_count": os.cpu_count() or 1,
        "torch_installed": False,
        "torch_version": None,
        "cuda_available": False,
        "mps_available": False,
        "device": "cpu",
        "gpu_name": None,
        "gpu_vram_gb": None,
        "recommended_preset": CPU_MINI_CONFIG["preset_name"],
        "recommended_config": CPU_MINI_CONFIG,
        "upgrade_note": (
            "No GPU detected on this machine. Using Navin-Mini CPU preset so the full "
            "pipeline runs end-to-end here. For large-scale LLM training, SDXL image "
            "generation, or CogVideoX/AnimateDiff video generation, run "
            "gpu_setup/Navin_AI_Colab_GPU.ipynb on Google Colab/Kaggle or a CUDA GPU PC."
        ),
    }

    try:
        import torch

        info["torch_installed"] = True
        info["torch_version"] = torch.__version__
        if torch.cuda.is_available():
            info["cuda_available"] = True
            info["device"] = "cuda"
            info["gpu_name"] = torch.cuda.get_device_name(0)
            props = torch.cuda.get_device_properties(0)
            info["gpu_vram_gb"] = round(props.total_memory / (1024**3), 2)
            info["recommended_preset"] = GPU_STANDARD_CONFIG["preset_name"]
            info["recommended_config"] = GPU_STANDARD_CONFIG
            info["upgrade_note"] = "CUDA GPU detected! Mixed-precision (bfloat16/fp16) training enabled."
        elif getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
            info["mps_available"] = True
            info["device"] = "mps"
            info["gpu_name"] = "Apple Silicon Metal GPU"
            info["recommended_preset"] = GPU_STANDARD_CONFIG["preset_name"]
            info["recommended_config"] = GPU_STANDARD_CONFIG
            info["upgrade_note"] = "Apple Metal GPU detected!"
    except ImportError:
        pass

    return info


if __name__ == "__main__":
    print(json.dumps(check_hardware(), indent=2))
