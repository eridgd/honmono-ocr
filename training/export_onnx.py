"""Export a trained model to ONNX: fp32.onnx, fp16.onnx and int8.onnx (weights only).

    python training/export_onnx.py small data/models/small/best_accuracy data/models/small/onnx
"""

import argparse
import runpy
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


def export_paddle(config, checkpoint, out):
    """Run PaddleOCR's own export, with linear layers written as matmul + add."""
    import paddle
    import paddle.nn.functional as F

    def linear(x, weight, bias=None, name=None):
        y = paddle.matmul(x, weight)
        return y if bias is None else paddle.add(y, bias)

    F.linear = linear
    sys.path.insert(0, "PaddleOCR")
    sys.argv = ["export_model.py", "-c", str(config), "-o", f"Global.pretrained_model={checkpoint}",
                f"Global.save_inference_dir={out}"]
    runpy.run_path("PaddleOCR/tools/export_model.py", run_name="__main__")


def int8_weights(model):
    """Store convolution and matmul weights as 8-bit integers, one scale per output channel. Activations stay float."""
    from onnx import TensorProto, helper, numpy_helper

    tensors = {t.name: t for t in model.graph.initializer}
    axes = {}
    for node in model.graph.node:
        if node.op_type == "Conv" and node.input[1] in tensors:
            axes[node.input[1]] = 0
        elif node.op_type == "MatMul" and node.input[1] in tensors and len(tensors[node.input[1]].dims) == 2:
            axes[node.input[1]] = 1
    nodes = []
    for name, axis in axes.items():
        w = numpy_helper.to_array(tensors[name]).astype(np.float32)
        top = np.abs(w).max(axis=tuple(i for i in range(w.ndim) if i != axis))
        scale = np.where(top > 0, top / 127.0, 1.0).astype(np.float32)
        q = np.clip(np.rint(w / scale.reshape([-1 if i == axis else 1 for i in range(w.ndim)])), -127, 127)
        model.graph.initializer.remove(tensors[name])
        model.graph.initializer.extend([
            numpy_helper.from_array(q.astype(np.int8), name + "_q8"),
            numpy_helper.from_array(scale, name + "_scale"),
            helper.make_tensor(name + "_zp", TensorProto.INT8, [len(scale)], [0] * len(scale)),
        ])
        nodes.append(helper.make_node("DequantizeLinear", [name + "_q8", name + "_scale", name + "_zp"], [name],
                                      name="DQ_" + name, axis=axis))
    for i, node in enumerate(nodes):
        model.graph.node.insert(i, node)
    return model


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("size", choices=("small", "tiny"))
    ap.add_argument("checkpoint", help="path without the .pdparams ending")
    ap.add_argument("out", type=Path)
    ap.add_argument("--paddle-only", type=Path, help=argparse.SUPPRESS)
    a = ap.parse_args()
    config = HERE / "configs" / f"{a.size}.yml"
    if a.paddle_only:
        return export_paddle(config, a.checkpoint, a.paddle_only)

    import onnx
    import onnxsim
    import paddle2onnx
    from onnxconverter_common import float16

    a.out.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        subprocess.run([sys.executable, __file__, a.size, a.checkpoint, str(a.out), "--paddle-only", tmp], check=True)
        raw = f"{tmp}/raw.onnx"
        paddle2onnx.export(f"{tmp}/inference.json", f"{tmp}/inference.pdiparams", raw, opset_version=14)
        fp32, ok = onnxsim.simplify(onnx.load(raw))
        assert ok, "onnxsim check failed"
    onnx.save(fp32, a.out / "fp32.onnx")
    onnx.save(int8_weights(onnx.load(a.out / "fp32.onnx")), a.out / "int8.onnx")
    onnx.save(float16.convert_float_to_float16(fp32, keep_io_types=True), a.out / "fp16.onnx")
    for f in sorted(a.out.glob("*.onnx")):
        onnx.checker.check_model(str(f))
        print(f"{f}  {f.stat().st_size:,} bytes")


if __name__ == "__main__":
    main()
