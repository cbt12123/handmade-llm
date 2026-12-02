"""Build TensorRT engines inside the SAME Triton image that will serve them."""
import argparse,time,json
from pathlib import Path
import tensorrt as trt

p=argparse.ArgumentParser();p.add_argument('--fp16',action='store_true');args=p.parse_args()
root=Path('/workspace/outputs/part07');out=root/'build';out.mkdir(exist_ok=True)
logger=trt.Logger(trt.Logger.INFO)
builder=trt.Builder(logger)
network=builder.create_network(1<<int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH))
parser=trt.OnnxParser(network,logger)
assert parser.parse_from_file(str(out/'bge.onnx')), '\n'.join(str(parser.get_error(i)) for i in range(parser.num_errors))
config=builder.create_builder_config();config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE,2<<30)
if args.fp16:config.set_flag(trt.BuilderFlag.FP16)
profile=builder.create_optimization_profile()
for i in range(network.num_inputs):
    name=network.get_input(i).name
    profile.set_shape(name,(1,8),(8,128),(32,512))
config.add_optimization_profile(profile)
start=time.perf_counter();engine=builder.build_serialized_network(network,config)
elapsed=time.perf_counter()-start
if engine is None:raise RuntimeError('TensorRT engine build failed')
name='bge_fp16' if args.fp16 else 'bge_fp32'
dest=out/'triton_models'/name/'1';dest.mkdir(parents=True,exist_ok=True)
(dest/'model.plan').write_bytes(engine)
inputs=',\n'.join('  { name: "'+network.get_input(i).name+'" data_type: TYPE_INT64 dims: [ -1 ] }' for i in range(network.num_inputs))
text='name: "'+name+'"\nplatform: "tensorrt_plan"\nmax_batch_size: 32\ninput [\n'+inputs+'\n]\noutput [ { name: "embeddings" data_type: TYPE_FP32 dims: [ 768 ] } ]\ninstance_group [ { kind: KIND_GPU count: 1 } ]\n'
(dest.parent/'config.pbtxt').write_text(text)
report={'tensorrt':trt.__version__,'name':name,'build_seconds':elapsed,'engine_bytes':memoryview(engine).nbytes,'profile':{'min':[1,8],'opt':[8,128],'max':[32,512]},'tf32_disabled':False}
(root/(name+'-build.json')).write_text(json.dumps(report,indent=2))
print(json.dumps(report),flush=True)
