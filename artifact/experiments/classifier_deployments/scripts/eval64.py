""
import sys
import numpy as np, onnx
from onnx import TensorProto as T, numpy_helper as nh
from onnx.reference import ReferenceEvaluator
C1 = "records/revision/published_compilers"; stem = sys.argv[1]; at = [int(i) for i in sys.argv[2].split(",")]
m = onnx.load(f"{C1}/onnx/{stem}.onnx"); side = int(stem.split("_s")[-1].split("_")[0])


def double(t): return nh.from_array(nh.to_array(t).astype(np.float64), t.name) if t.data_type == T.FLOAT else t


def widen(g):
    for i in range(len(g.initializer)): g.initializer[i].CopyFrom(double(g.initializer[i]))
    for v in list(g.input) + list(g.output) + list(g.value_info):
        if v.type.tensor_type.elem_type == T.FLOAT: v.type.tensor_type.elem_type = T.DOUBLE
    for n in g.node:
        for q in n.attribute:
            if q.type == onnx.AttributeProto.TENSOR: q.t.CopyFrom(double(q.t))
            elif q.type == onnx.AttributeProto.GRAPH: widen(q.g)
            elif n.op_type == "Cast" and q.name == "to" and q.i == T.FLOAT: q.i = T.DOUBLE


widen(m.graph); run = ReferenceEvaluator(m); X = np.load(f"{C1}/inputs/inputs_s{side}.npy", mmap_mode="r")
Y = np.concatenate([np.asarray(run.run(None, {"input": np.asarray(X[i:i + 1], dtype=np.float64)})[0]).reshape(1, -1) for i in at])
assert Y.dtype == np.float64, Y.dtype
np.save(sys.argv[3], Y)
