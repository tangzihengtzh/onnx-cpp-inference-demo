# export_onnx.py
# 用已训练权重(.pt)导出 ONNX；可选 onnx-simplifier 简化；可选 ORT 数值校验

from __future__ import annotations
import argparse
from pathlib import Path
import torch
from Net import TinyCNN

def load_state_dict_smart(model: torch.nn.Module, ckpt_path: Path):
    sd = torch.load(str(ckpt_path), map_location="cpu")
    # 兼容 torch.save(model.state_dict()) / torch.save(model)
    if isinstance(sd, dict) and "state_dict" in sd:
        sd = sd["state_dict"]
    # 兼容 DataParallel 前缀
    new_sd = {}
    for k, v in sd.items():
        nk = k
        if k.startswith("module."):
            nk = k[len("module."):]
        new_sd[nk] = v
    model.load_state_dict(new_sd, strict=True)

def export_onnx(
    weights: Path,
    out_path: Path,
    opset: int = 12,
    dynamic_batch: bool = False,
    simplify: bool = True,
    verify: bool = True,
):
    # 1) 构建模型并加载权重
    model = TinyCNN(num_classes=10).eval()
    load_state_dict_smart(model, weights)

    # 2) 准备示例输入 (MNIST: 1x28x28)
    example = torch.zeros(1, 1, 28, 28, dtype=torch.float32)

    # 3) 导出 ONNX
    dyn_axes = {"input": {0: "batch"}, "output": {0: "batch"}} if dynamic_batch else None
    out_path.parent.mkdir(parents=True, exist_ok=True)
    torch.onnx.export(
        model,
        example,
        str(out_path),
        export_params=True,
        opset_version=opset,
        do_constant_folding=True,
        input_names=["input"],
        output_names=["output"],
        dynamic_axes=dyn_axes,
    )
    print(f"[OK] Exported ONNX: {out_path} (opset={opset}, dynamic_batch={dynamic_batch})")

    # 4) 可选：简化 (如果安装了 onnxsim)
    if simplify:
        try:
            import onnx
            from onnxsim import simplify as onnx_simplify
            onnx_model = onnx.load(str(out_path))
            onnx_model_simplified, check = onnx_simplify(onnx_model)
            if check:
                onnx.save(onnx_model_simplified, str(out_path))
                print("[OK] Simplified ONNX with onnx-simplifier.")
            else:
                print("[WARN] onnx-simplifier returned check=False; kept original.")
        except Exception as e:
            print(f"[WARN] Simplify skipped ({e}). Install: pip install onnx onnxsim")

    # 5) 可选：数值校验（若安装 onnxruntime）
    if verify:
        try:
            import numpy as np
            import onnxruntime as ort
            # 取随机输入，比较 PyTorch vs ORT 输出差异
            x = torch.randn(4, 1, 28, 28, dtype=torch.float32)
            with torch.no_grad():
                torch_out = model(x).numpy()

            sess = ort.InferenceSession(str(out_path), providers=["CPUExecutionProvider"])
            ort_out = sess.run(["output"], {"input": x.numpy()})[0]
            mae = np.mean(np.abs(torch_out - ort_out))
            print(f"[OK] ORT verify, MAE={mae:.6f}")
        except Exception as e:
            print(f"[WARN] ORT verify skipped ({e}). Install: pip install onnxruntime")

def parse_args():
    p = argparse.ArgumentParser(description="Export TinyCNN to ONNX")
    p.add_argument("--weights", type=str, default="weights/best.pt", help="PyTorch 权重路径")
    p.add_argument("--out", type=str, default="export/tinycnn.onnx", help="导出的 ONNX 路径")
    p.add_argument("--opset", type=int, default=12, help="ONNX opset 版本（建议 11~13）")
    p.add_argument("--dynamic-batch", action="store_true", help="导出动态 batch 维度")
    p.add_argument("--no-simplify", action="store_true", help="禁用 onnx-simplifier")
    p.add_argument("--no-verify", action="store_true", help="不做 onnxruntime 数值校验")
    return p.parse_args()

if __name__ == "__main__":
    args = parse_args()
    export_onnx(
        weights=Path(args.weights),
        out_path=Path(args.out),
        opset=args.opset,
        dynamic_batch=args.dynamic_batch,
        simplify=not args.no_simplify,
        verify=not args.no_verify,
    )
