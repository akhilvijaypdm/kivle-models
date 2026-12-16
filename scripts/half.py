"""Store an ONNX model's big weights as float16 (half the size); Cast nodes turn them back to float32 when loaded."""
import sys, numpy as np, onnx
from onnx import numpy_helper, helper, TensorProto
src, dst = sys.argv[1], sys.argv[2]
m = onnx.load(src); g = m.graph; casts = []
for init in list(g.initializer):
    if init.data_type == TensorProto.FLOAT and int(np.prod(init.dims)) >= 256:
        arr = numpy_helper.to_array(init).astype(np.float16); n16 = init.name + "__f16"
        g.initializer.remove(init); g.initializer.append(numpy_helper.from_array(arr, n16))
        casts.append(helper.make_node("Cast", [n16], [init.name], to=TensorProto.FLOAT))
for c in reversed(casts): g.node.insert(0, c)
onnx.save(m, dst)
print(dst, "ok")
