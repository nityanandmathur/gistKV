"""Convert VoxCPM-0.5B pytorch_model.bin -> model.safetensors in-place in the HF
snapshot, so nanovllm-voxcpm's safetensors-only loader can read it."""
import torch, os, sys
from safetensors.torch import save_file
from huggingface_hub import snapshot_download
snap = snapshot_download(sys.argv[1] if len(sys.argv) > 1 else "openbmb/VoxCPM-0.5B")
out = os.path.join(snap, "model.safetensors")
if not os.path.exists(out):
    ck = torch.load(os.path.join(snap, "pytorch_model.bin"), map_location="cpu", weights_only=True)
    sd = ck.get("state_dict", ck) if isinstance(ck, dict) else ck
    save_file({k: v.contiguous().clone() for k, v in sd.items() if torch.is_tensor(v)}, out)
    print("wrote", out)
else:
    print("exists", out)
