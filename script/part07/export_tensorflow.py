"""Convert identical PyTorch BERT weights to TF; export an explicit serving signature."""
import os
os.environ['TF_USE_LEGACY_KERAS']='1'
import numpy as np
import tensorflow as tf
from transformers import TFBertModel
from common import MODEL, OUT, NAMES, compare, save, retrieval,require_parity

def main():
    print('Converting same BGE checkpoint to TensorFlow',flush=True)
    tf.config.threading.set_intra_op_parallelism_threads(4)
    tf.config.threading.set_inter_op_parallelism_threads(2)
    for gpu in tf.config.list_physical_devices('GPU'):
        tf.config.experimental.set_memory_growth(gpu,True)
    model=TFBertModel.from_pretrained(MODEL,from_pt=True,local_files_only=True)
    class Serving(tf.Module):
        def __init__(self):
            super().__init__();self.model=model
        @tf.function(input_signature=[tf.TensorSpec([None,None],tf.int32,name=k) for k in NAMES])
        def serve(self,input_ids,attention_mask,token_type_ids):
            x=self.model(input_ids=input_ids,attention_mask=attention_mask,
                         token_type_ids=token_type_ids,training=False).last_hidden_state[:,0,:]
            return {'embeddings':tf.math.l2_normalize(tf.cast(x,tf.float32),axis=-1)}
    serving=Serving();ref=np.load(OUT/'build/reference.npz')
    feed={k:tf.constant(ref[k],dtype=tf.int32) for k in NAMES}
    actual=serving.serve(**feed)['embeddings'].numpy()
    metric=compare(ref['embeddings'],actual)
    require_parity(metric,min_cosine=0.99999,max_abs_error=0.0001,max_norm_error=0.00001)
    dest=OUT/'build/tf_models/bge/1'
    tf.saved_model.save(serving,str(dest),signatures={'serving_default':serving.serve})
    loaded=tf.saved_model.load(str(dest)).signatures['serving_default']
    reloaded=loaded(**feed)['embeddings'].numpy()
    reload_metric=compare(actual,reloaded)
    require_parity(reload_metric,min_cosine=0.99999,max_abs_error=0.0001,max_norm_error=0.00001)
    report={'tensorflow':tf.__version__,'gpus':[g.name for g in tf.config.list_physical_devices('GPU')],
            'pytorch_parity':metric,'savedmodel_parity':reload_metric,
            'retrieval':retrieval(actual),'signature':str(loaded.structured_input_signature)}
    save('tensorflow-validation.json',report);print(report,flush=True)

if __name__=='__main__':main()
