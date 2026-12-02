"""Capture live deployment metadata and selected real service logs, without credentials."""
from pathlib import Path
import subprocess,json,datetime

ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/'outputs/part07'
def command(*args,merge=False):
    r=subprocess.run(['wsl','-d','Ubuntu','--exec',*args],capture_output=True,encoding='utf-8',errors='replace',timeout=60)
    if r.returncode:raise RuntimeError(f'command failed: {args[0]} {r.stderr[-1000:]}')
    return (r.stdout+(r.stderr if merge else '')).replace('\x00','').strip()
def http(path):return json.loads(command('curl','--fail','--silent','http://127.0.0.1:18500'+path))
triton=http('/v2')
ready={name:command('curl','--fail','--silent','--output','/dev/null','--write-out','%{http_code}',
                   'http://127.0.0.1:18500/v2/models/'+name+'/ready')=='200'
       for name in ['bge_fp32','bge_fp16']}
assert all(ready.values()),ready
tf_status=json.loads(command('curl','--fail','--silent','http://127.0.0.1:18501/v1/models/bge'))
assert tf_status['model_version_status'][0]['state']=='AVAILABLE'
versions=json.loads(command('docker','exec','ch36-dev','python3','-c',
    "import sys,json,importlib.metadata as m;print(json.dumps({'python':sys.version,**{p:m.version(p) for p in ['torch','transformers','tensorflow-cpu','tf-keras','onnx','onnxruntime','numpy','protobuf','tensorflow-serving-api']}}))"))
triton_logs=command('docker','logs','ch36-triton',merge=True)
tf_logs=command('docker','logs','ch36-tf',merge=True)
device_lines=[line for line in tf_logs.splitlines() if 'Created device' in line and 'GPU:0' in line]
assert device_lines,'No TF Serving GPU device evidence'
gpu=command('/usr/lib/wsl/lib/nvidia-smi','--query-gpu=name,driver_version,memory.total,memory.used,utilization.gpu','--format=csv,noheader')
images=[]
official=json.loads((ROOT/'tmp/part07-image-metadata.json').read_text(encoding='utf-8'))
for name in ['nvcr.io/nvidia/tritonserver:25.08-py3','tensorflow/serving:2.15.1-gpu','ch36-trt-build:local']:
    data=command('docker','image','inspect',name,'--format','{{json .Id}}|{{.Size}}').split('|')
    images.append({'name':name,'id':json.loads(data[0]),'size_bytes':int(data[1])})
report={'recorded_at':datetime.datetime.now(datetime.timezone.utc).astimezone(datetime.timezone(datetime.timedelta(hours=8))).isoformat(),
        'gpu_csv_columns':['name','driver_version','memory.total','memory.used','utilization.gpu'],
        'gpu_csv':gpu,'gpu_shared':True,'wsl_kernel':command('uname','-r'),
        'docker':command('docker','version','--format','{{.Server.Version}}'),
        'conversion_environment':versions,'runtime_images':images,
        'triton_grpc_client_environment':json.loads(command('docker','exec','ch36-dev','/opt/ch36-grpc/bin/python','-c',
            "import json,importlib.metadata as m;print(json.dumps({p:m.version(p) for p in ['tritonclient','protobuf','grpcio']}))")),
        'native_tensorrt_package':command('docker','exec','ch36-trt-build','dpkg-query','-W','libnvinfer10'),
        'official_runtime_manifests':[{k:im[k] for k in ['name','manifest_digest']} for im in official],
        'triton_server':triton,'triton_models_ready':ready,'tf_status':tf_status,
        'tf_gpu_confirmed':True,'tf_device_evidence':device_lines[-1],
        'tf_memory_fraction':0.20,'tf_grpc_access':'Docker bridge IP:8500; client --url override',
        'note':'Shared GPU and educational probes; benchmark timing boundaries differ by tool.'}
for name,data in [('environment.json',report),('triton-metadata.json',triton),('tf-status.json',tf_status)]:
    (OUT/name).write_text(json.dumps(data,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
(OUT/'triton-startup.txt').write_text(triton_logs+'\n',encoding='utf-8')
(OUT/'tf-serving-startup.txt').write_text(tf_logs+'\n',encoding='utf-8')
keys=['Created device','SavedModel load for tags','READY','Started HTTPService','Started GRPCInferenceService','Exporting HTTP/REST API']
selected=[]
for label,logs in [('TF Serving',tf_logs),('Triton',triton_logs)]:
    selected+=['=== '+label+' ===']+[line for line in logs.splitlines() if any(k in line for k in keys)]
(OUT/'service-evidence.txt').write_text('\n'.join(selected)+'\n',encoding='utf-8')
print('Live metadata captured; both Triton models READY, TF model AVAILABLE with GPU device evidence.')
