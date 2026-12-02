"""Run in the PyTorch development container; exports normalized CLS vectors."""
import time
import numpy as np
import torch
import onnxruntime as ort
from transformers import AutoModel
from common import MODEL, OUT, NAMES, TEXTS, encode_inputs, compare, save, retrieval

class Embedding(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = AutoModel.from_pretrained(MODEL, local_files_only=True,
                                                attn_implementation='eager')
    def forward(self, input_ids, attention_mask, token_type_ids):
        x = self.encoder(input_ids=input_ids, attention_mask=attention_mask,
                         token_type_ids=token_type_ids).last_hidden_state[:,0,:]
        return torch.nn.functional.normalize(x.float(), p=2, dim=-1)

def main():
    print('Loading pinned BGE checkpoint',flush=True)
    torch.set_num_threads(4)
    OUT.mkdir(parents=True,exist_ok=True)
    work = OUT/'build';work.mkdir(exist_ok=True)
    model=Embedding().eval()
    print('PyTorch model loaded',flush=True)
    inputs=encode_inputs(TEXTS)
    tensors={k:torch.from_numpy(inputs[k]) for k in NAMES}
    with torch.inference_mode(): reference=model(**tensors).numpy()
    np.savez(work/'reference.npz',embeddings=reference,**inputs)
    print('Reference saved; exporting ONNX',flush=True)
    torch.onnx.export(model,tuple(tensors[k] for k in NAMES),work/'bge.onnx',
                      input_names=NAMES,output_names=['embeddings'],opset_version=17,dynamo=False,
                      dynamic_axes={**{k:{0:'batch',1:'sequence'} for k in NAMES},
                                    'embeddings':{0:'batch'}})
    options=ort.SessionOptions();options.intra_op_num_threads=4
    session=ort.InferenceSession(str(work/'bge.onnx'),sess_options=options,providers=['CPUExecutionProvider'])
    actual=session.run(None,{k:inputs[k] for k in NAMES})[0]
    parity=compare(reference,actual)
    assert parity['min_cosine']>0.99999
    shapes=[]
    for batch,length in [(1,8),(2,32),(4,128),(1,512)]:
        feed=encode_inputs(['测试不同长度的句子']*batch,length)
        with torch.inference_mode(): ref=model(**{k:torch.from_numpy(feed[k]) for k in NAMES}).numpy()
        np.savez(work/f'case-{batch}-{length}.npz',embeddings=ref,**feed)
        result=session.run(None,{k:feed[k] for k in NAMES})[0]
        metric=compare(ref,result);assert metric['min_cosine']>0.99999
        shapes.append({'batch':batch,'length':length,**metric})
    report={'torch':torch.__version__,'onnxruntime':ort.__version__,
            'shape':list(reference.shape),'onnx_bytes':(work/'bge.onnx').stat().st_size,
            'parity':parity,'dynamic_shapes':shapes,'retrieval':retrieval(reference)}
    save('onnx-validation.json',report);print(report,flush=True)

if __name__=='__main__':main()
