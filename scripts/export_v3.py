"""Kivle models v3 (downloaded by the app on first open).
- Albums / search / similar look / dress: the strongest MobileCLIP2 that exports (S4, else L-14, else B).
- Faces: InsightFace antelopev2 (SCRFD-10G finder + ResNet-100 Glint360K recogniser).
Writes everything to out/ plus manifest.json (sizes + SHA-256) for the app to check its downloads."""
import json, hashlib, os, sys, shutil, subprocess, urllib.request, zipfile
import numpy as np, torch, onnx, onnxruntime as ort, open_clip
import torch.nn.functional as F
from PIL import Image
from onnxruntime.quantization import quantize_dynamic, QuantType

OUT = "out"; os.makedirs(OUT, exist_ok=True)
def get(url, path):
    if not os.path.exists(path): urllib.request.urlretrieve(url, path)
    return path
imgs = [get("https://ultralytics.com/images/bus.jpg", "bus.jpg"), get("https://ultralytics.com/images/zidane.jpg", "zidane.jpg")]

model = None
for name, pre in [("MobileCLIP2-S4", "dfndr2b"), ("MobileCLIP2-L-14", "dfndr2b"), ("MobileCLIP2-B", "dfndr2b")]:
    try:
        model, _, preprocess = open_clip.create_model_and_transforms(name, pretrained=pre)
        tok = open_clip.get_tokenizer(name); print("using", name, pre); break
    except Exception as e:
        print("skip", name, repr(e)[:300])
if model is None: sys.exit("no clip")
model.eval()
try:
    from timm.utils.model import reparameterize_model
    model = reparameterize_model(model); print("reparameterized")
except Exception as e:
    print("no reparam", e)
print("image params", sum(p.numel() for p in model.visual.parameters()) / 1e6, "M; text params",
      sum(p.numel() for n, p in model.named_parameters() if not n.startswith("visual")) / 1e6, "M")
cfg = getattr(model.visual, "preprocess_cfg", {}) or {}
print("preprocess_cfg", cfg); print(preprocess)
size = cfg.get("size", 256); size = size[0] if isinstance(size, (list, tuple)) else size
mean = list(cfg.get("mean", (0.0, 0.0, 0.0))); std = list(cfg.get("std", (1.0, 1.0, 1.0)))

class Img(torch.nn.Module):
    def __init__(s, m): super().__init__(); s.m = m
    def forward(s, x): return F.normalize(s.m.encode_image(x), dim=-1)
enc = Img(model).eval()
torch.onnx.export(enc, torch.rand(1, 3, size, size), "clip32.onnx", input_names=["input"], output_names=["emb"],
                  dynamic_axes={"input": {0: "n"}, "emb": {0: "n"}}, opset_version=17, do_constant_folding=True, dynamo=False)
def prep(path):
    im = Image.open(path).convert("RGB"); w, h = im.size; s = min(w, h)
    im = im.crop(((w - s) // 2, (h - s) // 2, (w - s) // 2 + s, (h - s) // 2 + s)).resize((size, size), Image.BILINEAR)
    a = np.asarray(im).astype(np.float32) / 255.0
    return ((a - np.array(mean, np.float32)) / np.array(std, np.float32)).transpose(2, 0, 1)
x = np.stack([prep(p) for p in imgs])
with torch.no_grad(): ref = enc(torch.from_numpy(x)).numpy()
subprocess.run([sys.executable, "scripts/half.py", "clip32.onnx", f"{OUT}/kivle_clip.onnx"], check=True)
ef = ort.InferenceSession(f"{OUT}/kivle_clip.onnx").run(None, {"input": x})[0]
print("image fp16-storage vs torch", np.round((ef * ref).sum(1), 5))

class Txt(torch.nn.Module):
    def __init__(s, m): super().__init__(); s.m = m
    def forward(s, t): return F.normalize(s.m.encode_text(t), dim=-1)
tenc = Txt(model).eval()
torch.onnx.export(tenc, tok(["a photo of a red car"]), "text32.onnx", input_names=["tokens"], output_names=["emb"],
                  dynamic_axes={"tokens": {0: "n"}, "emb": {0: "n"}}, opset_version=17, do_constant_folding=True, dynamo=False)
pr = ["a photo of a red car", "beach sunset", "two dogs playing in the snow", "selfie with friends"]
t = tok(pr)
with torch.no_grad(): tr = tenc(t).numpy()
# Text model for search by description: int8 if it stays close, else half-size storage (exact).
quantize_dynamic("text32.onnx", "text8.onnx", weight_type=QuantType.QInt8)
c8 = (ort.InferenceSession("text8.onnx").run(None, {"tokens": t.numpy().astype(np.int64)})[0] * tr).sum(1)
print("text int8 vs torch", np.round(c8, 4))
if c8.min() >= 0.98: shutil.copy("text8.onnx", f"{OUT}/kivle_clip_text.onnx")
else: subprocess.run([sys.executable, "scripts/half.py", "text32.onnx", f"{OUT}/kivle_clip_text.onnx"], check=True)
inner = getattr(tok, "tokenizer", tok)
enc_map = getattr(inner, "encoder", None); ranks = getattr(inner, "bpe_ranks", None)
if enc_map is None or ranks is None: sys.exit("tokenizer is not CLIP BPE")
json.dump(enc_map, open(f"{OUT}/clip_vocab.json", "w"), ensure_ascii=False)
open(f"{OUT}/clip_merges.txt", "w", encoding="utf-8").write("\n".join(" ".join(p) for p, r in sorted(ranks.items(), key=lambda kv: kv[1])))

cfgj = json.load(open("scripts/albums.json"))
def embed(prompts):
    with torch.no_grad(): return F.normalize(model.encode_text(tok(prompts)), dim=-1).numpy()
def variants(ps):
    out = list(ps)
    for p in ps:
        if not p.lower().startswith(("a ", "an ", "the ", "photo")): out.append("a photo of " + p)
    return out
alb = []
for nm, ps in cfgj["albums"]:
    v = embed(variants(ps)).mean(0); alb.append(v / np.linalg.norm(v))
text = np.concatenate([np.stack(alb), embed(cfgj["background"])]).astype(np.float32)
pers = np.concatenate([embed(cfgj["person"]), embed(cfgj["noperson"])]).astype(np.float32)
text.tofile(f"{OUT}/clip_text.bin"); pers.tofile(f"{OUT}/clip_person.bin")
meta = {"model": name, "pretrained": pre, "size": int(size), "mean": mean, "std": std, "scale": float(model.logit_scale.exp().item()),
        "dim": int(text.shape[1]), "albums": [a for a, _ in cfgj["albums"]], "background": len(cfgj["background"]),
        "person": len(cfgj["person"]), "noperson": len(cfgj["noperson"]),
        "albums_version": name + "-" + hashlib.sha1(json.dumps(cfgj, sort_keys=True).encode()).hexdigest()[:12]}
json.dump(meta, open(f"{OUT}/clip_meta.json", "w"), indent=1, ensure_ascii=False)
print({k: v for k, v in meta.items() if k != "albums"})
for p, e in zip(imgs, ef):
    lg = text @ e * meta["scale"]; q = np.exp(lg - lg.max()); q /= q.sum()
    print(p, [(meta["albums"][k], round(float(q[k]), 3)) for k in np.argsort(-q[:len(alb)])[:5]])

# Faces: InsightFace antelopev2
zp = get("https://github.com/deepinsight/insightface/releases/download/v0.7/antelopev2.zip", "antelopev2.zip")
with zipfile.ZipFile(zp) as z:
    for n in z.namelist():
        if n.endswith("scrfd_10g_bnkps.onnx"): open("det.onnx", "wb").write(z.read(n))
        if n.endswith("glintr100.onnx"): open("rec.onnx", "wb").write(z.read(n))
shutil.copy("det.onnx", f"{OUT}/kivle_face_det.onnx")
subprocess.run([sys.executable, "scripts/half.py", "rec.onnx", f"{OUT}/kivle_face_rec.onnx"], check=True)
xx = np.random.rand(2, 3, 112, 112).astype(np.float32) * 2 - 1
a = ort.InferenceSession("rec.onnx").run(None, {"input.1": xx})[0]; b = ort.InferenceSession(f"{OUT}/kivle_face_rec.onnx").run(None, {"input.1": xx})[0]
print("face rec half vs full", [float(np.dot(a[i], b[i]) / np.linalg.norm(a[i]) / np.linalg.norm(b[i])) for i in range(2)])

files = []
for f in sorted(os.listdir(OUT)):
    p = os.path.join(OUT, f); h = hashlib.sha256()
    with open(p, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""): h.update(chunk)
    files.append({"name": f, "size": os.path.getsize(p), "sha256": h.hexdigest()})
json.dump({"version": "v3", "files": files}, open(f"{OUT}/manifest.json", "w"), indent=1)
print(json.dumps(files, indent=1))
