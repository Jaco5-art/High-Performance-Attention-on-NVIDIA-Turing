import json
import torch
from torch.utils.cpp_extension import CUDA_HOME

info = {'torch': torch.__version__, 'torch_cuda': torch.version.cuda, 'cuda_home': CUDA_HOME,
        'cuda_available': torch.cuda.is_available()}
if info['cuda_available']:
    p = torch.cuda.get_device_properties(0)
    info.update(gpu=p.name, capability=list(torch.cuda.get_device_capability()),
                vram_bytes=p.total_memory, sm_count=p.multi_processor_count)
print(json.dumps(info, indent=2))
