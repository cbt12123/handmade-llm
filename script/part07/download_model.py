"""Download only one checkpoint at a pinned revision; retain hashes, not access tokens."""
import hashlib,json
from huggingface_hub import snapshot_download
from common import MODEL,save

REVISION='f03589ceff5aac7111bd60cfc7d497ca17ecac65'
snapshot_download('BAAI/bge-base-zh-v1.5',revision=REVISION,local_dir=MODEL,
                  allow_patterns=['config.json','pytorch_model.bin','tokenizer.json',
                                  'tokenizer_config.json','special_tokens_map.json','vocab.txt'])
files={p.name:{'bytes':p.stat().st_size,'sha256':hashlib.sha256(p.read_bytes()).hexdigest()}
       for p in MODEL.iterdir() if p.is_file()}
save('model-manifest.json',{'repo':'BAAI/bge-base-zh-v1.5','revision':REVISION,'files':files})
print(json.dumps(files,indent=2))
