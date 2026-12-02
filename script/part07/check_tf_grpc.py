"""TF Serving gRPC client, uses the TF/protobuf-4 environment, not Triton client venv."""
import argparse,time
import numpy as np
import tensorflow as tf
import grpc
from tensorflow_serving.apis import predict_pb2,prediction_service_pb2_grpc
from common import OUT,NAMES,compare,require_parity,save,encode_inputs

p=argparse.ArgumentParser();p.add_argument('--url',default='127.0.0.1:18505');args=p.parse_args()
def request(feed):
    q=predict_pb2.PredictRequest();q.model_spec.name='bge';q.model_spec.signature_name='serving_default'
    for name in NAMES:q.inputs[name].CopyFrom(tf.make_tensor_proto(feed[name].astype('int32')))
    return q
ref=np.load(OUT/'build/reference.npz')
with grpc.insecure_channel(args.url) as channel:
    stub=prediction_service_pb2_grpc.PredictionServiceStub(channel)
    result=tf.make_ndarray(stub.Predict(request({k:ref[k] for k in NAMES}),timeout=60).outputs['embeddings'])
    metric=compare(ref['embeddings'],result);require_parity(metric)
    samples=[]
    for batch,length in [(1,32),(8,128),(1,512)]:
        q=request(encode_inputs(['GPU部署和模型性能优化']*batch,length))
        for _ in range(5):stub.Predict(q,timeout=60)
        times=[]
        for _ in range(30):
            start=time.perf_counter();tf.make_ndarray(stub.Predict(q,timeout=60).outputs['embeddings'])
            times.append((time.perf_counter()-start)*1000)
        samples.append({'batch':batch,'length':length,'milliseconds':times,'p50_ms':float(np.median(times)),
                        'p95_ms':float(np.percentile(times,95)),'texts_per_second':batch/(np.mean(times)/1000)})
save('tf-grpc-validation.json',{'protocol':'TF Serving gRPC','shape':list(result.shape),
     'parity':metric,'samples':samples,'timing':'prebuilt protobuf request, includes RPC and response decoding; excludes request serialization setup and tokenization'})
print('TF Serving gRPC passed',metric,samples,flush=True)
