#!/usr/bin/env python3
"""Convert a native FunASR SenseVoiceSmall checkpoint to a zstt safetensors dir.

Stdlib only (zipfile + pickle). Usage:
    python3 tools/convert_sensevoice.py <model-dir> <out-dir>

Input dir must contain model.pt (+ config.yaml / *.bpe.model typically).
Output dir gets: model.safetensors, config.json (model_type=sensevoice),
and a copy of the SentencePiece .bpe.model referenced by configuration.json
(or the conventional spectok filename). zstt also loads the native dir
directly; this converter exists for inspection/debugging and parity tools.
"""
import collections
import io
import json
import os
import pickle
import shutil
import struct
import sys
import zipfile


class Tensor:
    def __init__(self, storage, offset, size, stride):
        self.storage = storage  # (dtype_name, storage_id)
        self.offset = offset
        self.size = tuple(size)
        self.stride = tuple(stride) if stride is not None else None


def _rebuild(storage, offset, size, stride=None, requires_grad=False, backward_hooks=None):
    return Tensor(storage, offset, size, stride)


class _Unpickler(pickle.Unpickler):
    def find_class(self, module, name):
        if module == "collections" and name == "OrderedDict":
            return collections.OrderedDict
        if module == "torch._utils" and name == "_rebuild_tensor_v2":
            return _rebuild
        if module == "torch" and name.endswith("Storage"):
            return (name,)
        raise ImportError(f"unsupported pickle global {module}.{name}")

    def persistent_load(self, pid):
        # torch zip: pid = ('storage', FloatStorage, '0', 'cpu', numel)
        if isinstance(pid, tuple) and len(pid) >= 3 and pid[0] == "storage":
            dtype_name = pid[1][0] if isinstance(pid[1], tuple) else str(pid[1])
            return (dtype_name, str(pid[2]))
        raise ImportError(f"unsupported persistent id {pid!r}")


def parse_yaml_subset(path):
    """Minimal scalar parser for encoder_conf/frontend_conf sections."""
    out = {"encoder_conf": {}, "frontend_conf": {}}
    section = None
    with open(path) as f:
        for raw in f:
            line = raw.strip()
            if not line or line.startswith("#"):
                continue
            if ":" not in line:
                continue
            key, _, val = line.partition(":")
            key, val = key.strip(), val.strip()
            indented = raw[:1] in (" ", "\t")
            if not indented and not val:
                section = key
                continue
            try:
                num = int(val)
            except ValueError:
                continue
            if section in out:
                out[section][key] = num
    return out


def main():
    if len(sys.argv) != 3:
        raise SystemExit("usage: convert_sensevoice.py <model-dir> <out-dir>")
    in_dir, out_dir = sys.argv[1], sys.argv[2]
    pt_path = os.path.join(in_dir, "model.pt")
    if not os.path.exists(pt_path):
        raise SystemExit(f"model.pt not found in {in_dir}")
    os.makedirs(out_dir, exist_ok=True)

    zf = zipfile.ZipFile(pt_path)
    names = zf.namelist()
    pkl_name = next((n for n in names if n.endswith("data.pkl")), None)
    if pkl_name is None:
        raise SystemExit("data.pkl not found in model.pt (not a torch zip checkpoint?)")
    prefix = pkl_name[: -len("data.pkl")]
    sd = _Unpickler(io.BytesIO(zf.read(pkl_name))).load()
    if not isinstance(sd, dict) or not sd:
        raise SystemExit("model.pt does not contain a state dict")

    header = {}
    payloads = []
    offset = 0
    vocab = 0
    for name, t in sd.items():
        if not isinstance(t, Tensor):
            continue
        dtype_name, storage_id = t.storage
        if dtype_name != "FloatStorage":
            raise SystemExit(f"unsupported storage dtype {dtype_name} for {name}")
        numel = 1
        for d in t.size:
            numel *= d
        if t.size and t.stride is not None:
            expect = 1
            ok = True
            for d, s in zip(reversed(t.size), reversed(t.stride)):
                if s != expect:
                    ok = False
                expect *= d
            if not ok:
                raise SystemExit(f"non-contiguous tensor {name} unsupported")
        raw = zf.read(f"{prefix}data/{storage_id}")
        start = t.offset * 4
        chunk = raw[start:start + numel * 4]
        if len(chunk) != numel * 4:
            raise SystemExit(f"tensor {name} extends past storage {storage_id}")
        header[name] = {
            "dtype": "F32",
            "shape": list(t.size),
            "data_offsets": [offset, offset + len(chunk)],
        }
        payloads.append(chunk)
        offset += len(chunk)
        if name == "ctc.ctc_lo.weight":
            vocab = t.size[0]

    header_bytes = json.dumps(header).encode()
    with open(os.path.join(out_dir, "model.safetensors"), "wb") as f:
        f.write(struct.pack("<Q", len(header_bytes)))
        f.write(header_bytes)
        for chunk in payloads:
            f.write(chunk)

    yaml_cfg = parse_yaml_subset(os.path.join(in_dir, "config.yaml")) if os.path.exists(
        os.path.join(in_dir, "config.yaml")) else {"encoder_conf": {}, "frontend_conf": {}}
    enc, front = yaml_cfg["encoder_conf"], yaml_cfg["frontend_conf"]
    config = {
        "model_type": "sensevoice",
        "input_size": front.get("n_mels", 80) * front.get("lfr_m", 7),
        "output_size": enc.get("output_size", 512),
        "attention_heads": enc.get("attention_heads", 4),
        "linear_units": enc.get("linear_units", 2048),
        "num_blocks": enc.get("num_blocks", 50),
        "tp_blocks": enc.get("tp_blocks", 20),
        "kernel_size": enc.get("kernel_size", 11),
        "n_mels": front.get("n_mels", 80),
        "lfr_m": front.get("lfr_m", 7),
        "lfr_n": front.get("lfr_n", 6),
        "win_length": front.get("frame_length", 25) * front.get("fs", 16000) // 1000,
        "vocab_size": vocab,
        "blank_id": 0,
    }
    with open(os.path.join(out_dir, "config.json"), "w") as f:
        json.dump(config, f, indent=2)

    copied = False
    conf_json = os.path.join(in_dir, "configuration.json")
    if os.path.exists(conf_json) and ".bpe.model" in open(conf_json).read():
        text = open(conf_json).read()
        start = text.index(".bpe.model")
        while start > 0 and (text[start - 1].isalnum() or text[start - 1] in "_-."):
            start -= 1
        bpe_name = text[start:text.index(".bpe.model") + len(".bpe.model")]
        src = os.path.join(in_dir, bpe_name)
        if os.path.exists(src):
            shutil.copyfile(src, os.path.join(out_dir, bpe_name))
            shutil.copyfile(conf_json, os.path.join(out_dir, "configuration.json"))
            copied = True
    if not copied:
        for name in os.listdir(in_dir):
            if name.endswith(".bpe.model"):
                shutil.copyfile(os.path.join(in_dir, name), os.path.join(out_dir, name))
                copied = True
                break
    print(f"converted {len(payloads)} tensors -> {out_dir}")


if __name__ == "__main__":
    main()
