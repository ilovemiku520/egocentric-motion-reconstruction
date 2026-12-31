"""Convert only numeric landmark and status fields of the pinned Arete table. No code from the dataset."""
import hashlib
from pathlib import Path
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
D=Path(__file__).resolve().parent
file=D/'incoming/labels.parquet'
assert hashlib.sha256(file.read_bytes()).hexdigest()=='1834a43a26a0ae0e317a9d7576d75ae3ad20830fc6958795a2f732e5b5f96fb6'
pa.set_cpu_count(1)
pa.set_io_thread_count(1)
f=pq.ParquetFile(file,arrow_extensions_enabled=False)
assert f.metadata.num_rows==10827
def read(col,size):
    a=f.read(columns=[col],use_threads=False)[col].combine_chunks()
    if size:
        assert a.type==pa.list_(pa.float32(),size)
        a=a.values
    else: assert a.type==pa.int64()
    assert a.null_count==0
    return a.to_numpy()
xyz=read('observation.hands.kp3d',126).reshape(-1,2,21,3)
ok=read('observation.hands.kp3d_status',42).reshape(-1,2,21)
episode=read('episode_index',None)
frame=read('frame_index',None)
assert np.isin(ok,[0,1,2]).all() and np.isfinite(xyz).all() and np.max(abs(xyz))<5
print(xyz.shape,np.unique(episode).size,int(np.sum(np.all(ok==1,axis=2))))
np.savez_compressed(D/'arete.npz',xyz=xyz,ok=(ok==1),episode=episode,frame=frame)

