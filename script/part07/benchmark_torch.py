"""GPU-only timing for the PyTorch wrapper, independent of HTTP timings."""
import time
import numpy as np
import torch
from common import OUT,NAMES,encode_inputs,save
from export_onnx import Embedding

torch.set_num_threads(4)
assert torch.cuda.is_available(),'GPU baseline requires CUDA PyTorch'
report={'torch':torch.__version__,'device':torch.cuda.get_device_name(),'results':[]}
for dtype in [torch.float32,torch.float16]:
    model=Embedding().eval().cuda().to(dtype)
    for batch,length in [(1,32),(8,128),(1,512)]:
        feed=encode_inputs(['GPU部署和模型性能优化']*batch,length)
        inputs={k:torch.from_numpy(feed[k]).cuda() for k in NAMES}
        for k in NAMES:
            dest=OUT/'build'/f'input-{batch}-{length}-{k}.bin';feed[k].astype('int64').tofile(dest)
        with torch.inference_mode():
            for _ in range(5):model(**inputs)
            torch.cuda.synchronize();samples=[]
            for _ in range(30):
                start=torch.cuda.Event(enable_timing=True);end=torch.cuda.Event(enable_timing=True)
                start.record();model(**inputs);end.record();end.synchronize()
                samples.append(start.elapsed_time(end))
        report['results'].append({'dtype':str(dtype),'batch':batch,'length':length,
                                  'milliseconds':samples,'p50_ms':float(np.median(samples)),
                                  'p95_ms':float(np.percentile(samples,95))})
    del model;torch.cuda.empty_cache()
save('torch-gpu-benchmark.json',report);print(report,flush=True)
