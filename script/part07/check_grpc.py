"""Triton gRPC parity check, in a separate protobuf-5 client environment."""
import numpy as np
import tritonclient.grpc as grpcclient
from common import OUT,NAMES,compare,require_parity,save

reference=np.load(OUT/'build/reference.npz')
with grpcclient.InferenceServerClient('127.0.0.1:18504') as client:
    assert client.is_model_ready('bge_fp16')
    inputs=[]
    for name in NAMES:
        array=reference[name].astype('int64')
        tensor=grpcclient.InferInput(name,array.shape,'INT64')
        tensor.set_data_from_numpy(array);inputs.append(tensor)
    response=client.infer('bge_fp16',inputs,outputs=[grpcclient.InferRequestedOutput('embeddings')])
    result=response.as_numpy('embeddings')
metric=compare(reference['embeddings'],result);require_parity(metric)
save('grpc-validation.json',{'protocol':'Triton gRPC v2','shape':list(result.shape),'parity':metric})
print('Triton gRPC parity passed',metric,flush=True)
