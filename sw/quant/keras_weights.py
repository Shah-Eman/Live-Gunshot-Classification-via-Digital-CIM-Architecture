#!/usr/bin/env python3
"""Read the weights of a saved Keras 3 `.keras` model with nothing but numpy.

`quantize.py` needs only the kernels and biases of `model_quick.keras` (and later
of the trained model). Importing TensorFlow or JAX just to read 15,093 numbers is
slow and makes the integer lane depend on the training environment, so this file
reads them directly.

A `.keras` file is a zip archive:

    config.json          the architecture (layer classes, names, shapes)
    model.weights.h5     the weights, in an HDF5 file
    metadata.json        Keras version and save date

The weights file written by Keras 3.x with h5py's default settings uses the
oldest HDF5 layout (superblock version 0, object header version 1, group B-trees,
contiguous datasets). `_MiniHDF5` below reads exactly that subset. If it meets
anything else (a newer layout, chunked or compressed data) it raises an error
instead of guessing, and `load_keras_weights` then falls back to `h5py` if that
package is installed.

Layer paths in the weights file are class based (`layers/conv1d`,
`layers/conv1d_1`, `layers/dense`, ...), not the names given in `cnn1d.py`. The
loader therefore takes the layer order and names from `config.json` and maps the
k-th Conv1D layer to `conv1d` (k = 0) or `conv1d_<k>`, the k-th Dense layer to
`dense` or `dense_<k>`. Every kernel shape is checked, so a wrong mapping cannot
go unnoticed.

    from keras_weights import load_keras_weights
    w = load_keras_weights("sw/models/model_quick.keras")
    w["conv1"]["kernel"].shape      # (64, 1, 16), float32, Keras Conv1D kernel (k, Cin, Cout)
    w["dense"]["bias"].shape        # (5,)

`python sw/quant/keras_weights.py model.keras` prints every layer and its shape.
"""
from __future__ import annotations

import io
import json
import sys
import zipfile
from pathlib import Path

import numpy as np

REF_DIR = str(Path(__file__).resolve().parents[1] / "ref")
if REF_DIR not in sys.path:
    sys.path.insert(0, REF_DIR)
from ref_int import CONVS, INPUT_LEN, NUM_CLASSES, POOL  # noqa: E402

_WEIGHTED = {"Conv1D": "conv1d", "Dense": "dense"}


class WeightsFormatError(RuntimeError):
    """The weights file uses an HDF5 feature this reader does not handle."""


# --------------------------------------------------------------------------
# A very small HDF5 reader (superblock v0, object header v1, contiguous data)
# --------------------------------------------------------------------------
class _MiniHDF5:
    def __init__(self, data: bytes):
        self.d = data
        if data[:8] != b"\x89HDF\r\n\x1a\n":
            raise WeightsFormatError("not an HDF5 file")
        if data[8] != 0:
            raise WeightsFormatError(f"HDF5 superblock version {data[8]} is not supported")
        if data[13] != 8 or data[14] != 8:
            raise WeightsFormatError("only 8-byte offsets and lengths are supported")
        self.root = self._entry(0x38)       # root group symbol-table entry, superblock v0

    def _u(self, off: int, n: int) -> int:
        return int.from_bytes(self.d[off:off + n], "little")

    def _entry(self, off: int) -> dict:
        e = {"name_off": self._u(off, 8), "hdr": self._u(off + 8, 8), "ctype": self._u(off + 16, 4)}
        if e["ctype"] == 1:                  # cached B-tree and heap addresses of a group
            e["btree"], e["heap"] = self._u(off + 24, 8), self._u(off + 32, 8)
        return e

    def _messages(self, hdr: int):
        if self.d[hdr] != 1:
            raise WeightsFormatError("only version 1 object headers are supported")
        blocks = [(hdr + 16, self._u(hdr + 8, 4))]
        while blocks:
            off, length = blocks.pop(0)
            end = off + length
            while off + 8 <= end:
                mtype, size = self._u(off, 2), self._u(off + 2, 2)
                body = off + 8
                if mtype == 0x10:            # header continuation
                    blocks.append((self._u(body, 8), self._u(body + 8, 8)))
                elif mtype != 0:
                    yield mtype, body
                off = body + size

    def _heap_name(self, heap: int, name_off: int) -> str:
        if self.d[heap:heap + 4] != b"HEAP":
            raise WeightsFormatError("bad local heap")
        start = self._u(heap + 24, 8) + name_off
        return self.d[start:self.d.index(b"\x00", start)].decode()

    def _group_children(self, btree: int, heap: int) -> dict:
        out: dict = {}

        def walk(node: int) -> None:
            if self.d[node:node + 4] != b"TREE" or self.d[node + 4] != 0:
                raise WeightsFormatError("bad group B-tree node")
            level, used = self.d[node + 5], self._u(node + 6, 2)
            kids, p = [], node + 32          # skip header and key 0
            for _ in range(used):
                kids.append(self._u(p, 8))
                p += 16                      # child pointer + next key
            for kid in kids:
                if level > 0:
                    walk(kid)
                    continue
                if self.d[kid:kid + 4] != b"SNOD":
                    raise WeightsFormatError("bad symbol-table node")
                for i in range(self._u(kid + 6, 2)):
                    e = self._entry(kid + 8 + 40 * i)
                    out[self._heap_name(heap, e["name_off"])] = e

        walk(btree)
        return out

    def children(self, e: dict) -> dict:
        if e["ctype"] == 1:
            return self._group_children(e["btree"], e["heap"])
        for mtype, body in self._messages(e["hdr"]):
            if mtype == 0x11:                # symbol-table message
                return self._group_children(self._u(body, 8), self._u(body + 8, 8))
        return {}

    def is_dataset(self, e: dict) -> bool:
        return any(m == 0x08 for m, _ in self._messages(e["hdr"]))

    def dataset(self, e: dict) -> np.ndarray:
        shape = dtype = layout = None
        for mtype, body in self._messages(e["hdr"]):
            if mtype == 0x01:                # dataspace
                version, ndim = self.d[body], self.d[body + 1]
                first = body + (8 if version == 1 else 4)
                shape = tuple(self._u(first + 8 * i, 8) for i in range(ndim))
            elif mtype == 0x03:              # datatype
                cls, size, bits = self.d[body] & 0x0F, self._u(body + 4, 4), self._u(body + 1, 3)
                order = "<" if (bits & 1) == 0 else ">"
                if cls == 1:
                    dtype = np.dtype(f"{order}f{size}")
                elif cls == 0:
                    dtype = np.dtype(f"{order}{'i' if bits & 8 else 'u'}{size}")
                else:
                    raise WeightsFormatError(f"datatype class {cls} is not supported")
            elif mtype == 0x08:              # data layout
                if self.d[body] != 3:
                    raise WeightsFormatError(f"data layout version {self.d[body]} is not supported")
                if self.d[body + 1] == 1:
                    layout = (self._u(body + 2, 8), self._u(body + 10, 8))
                elif self.d[body + 1] == 0:
                    layout = (body + 4, self._u(body + 2, 2))
                else:
                    raise WeightsFormatError("chunked or compressed datasets are not supported")
        if shape is None or dtype is None or layout is None:
            raise WeightsFormatError("dataset without shape, type or layout")
        count = int(np.prod(shape)) if shape else 1
        offset, size = layout
        if size != count * dtype.itemsize:
            raise WeightsFormatError("dataset size disagrees with its shape")
        arr = np.frombuffer(self.d, dtype=dtype, count=count, offset=offset).reshape(shape)
        return arr.astype(dtype.newbyteorder("="), copy=True)

    def datasets(self, e: dict | None = None, path: str = ""):
        for name, child in sorted(self.children(e or self.root).items()):
            p = f"{path}/{name}"
            if self.is_dataset(child):
                yield p, child
            else:
                yield from self.datasets(child, p)


def _read_all_builtin(h5_bytes: bytes) -> dict[str, np.ndarray]:
    h5 = _MiniHDF5(h5_bytes)
    return {p: h5.dataset(e) for p, e in h5.datasets()}


def _read_all_h5py(h5_bytes: bytes) -> dict[str, np.ndarray]:
    import h5py                              # optional fallback

    out: dict[str, np.ndarray] = {}
    with h5py.File(io.BytesIO(h5_bytes), "r") as f:
        def visit(name, obj):
            if isinstance(obj, h5py.Dataset):
                out["/" + name] = np.asarray(obj)
        f.visititems(visit)
    return out


# --------------------------------------------------------------------------
# Public API
# --------------------------------------------------------------------------
def _weighted_layers(config: dict) -> list[tuple[str, str, str]]:
    """(layer name, class name, class-based path stem) for every layer that has weights."""
    counts: dict[str, int] = {}
    out = []
    for layer in config["config"]["layers"]:
        cls = layer["class_name"]
        if cls not in _WEIGHTED:
            continue
        base = _WEIGHTED[cls]
        k = counts.get(base, 0)
        counts[base] = k + 1
        out.append((layer["config"]["name"], cls, base if k == 0 else f"{base}_{k}"))
    return out


def _check_architecture(config: dict) -> None:
    """Weight shapes alone cannot distinguish different strides or window lengths."""

    pool = ("MaxPooling1D", dict(pool_size=[POOL], strides=[POOL], padding="valid"))
    expected = [("InputLayer", {})]
    for name, (k, stride, padding, _, channels) in CONVS.items():
        expected.append(("Conv1D", dict(name=name, kernel_size=[k], filters=channels,
                                        strides=[stride], padding=padding, activation="relu",
                                        dilation_rate=[1], groups=1)))
        if name in ("conv1", "conv2"):
            expected.append(pool)
    expected.extend([("GlobalAveragePooling1D", dict(keepdims=False)),
                     ("Dense", dict(name="dense", units=NUM_CLASSES, activation="linear"))])
    layers = config["config"]["layers"]
    if [layer["class_name"] for layer in layers] != [kind for kind, _ in expected]:
        raise WeightsFormatError("layer sequence differs from spec 5.1")
    inp = layers[0]["config"]
    shape = inp.get("batch_shape") or inp.get("batch_input_shape") or []
    if shape[1:] != [INPUT_LEN, 1]:
        raise WeightsFormatError(f"expected input ({INPUT_LEN}, 1), got {shape}")
    for layer, (kind, fields) in zip(layers, expected):
        cfg = layer["config"]
        if cfg.get("data_format", "channels_last") != "channels_last":
            raise WeightsFormatError(f"{kind}: expected channels_last")
        for key, value in fields.items():
            if cfg.get(key) != value:
                raise WeightsFormatError(f"{kind}: expected {key}={value}, got {cfg.get(key)}")


def load_keras_weights(path: str | Path) -> dict[str, dict[str, np.ndarray]]:
    """Kernels and biases of a `.keras` model: `{layer name: {"kernel", "bias"}}`.

    Arrays are float32 exactly as stored. Layers appear in network order.
    """
    with zipfile.ZipFile(path) as z:
        config = json.loads(z.read("config.json"))
        _check_architecture(config)
        h5_bytes = z.read("model.weights.h5")
    try:
        arrays = _read_all_builtin(h5_bytes)
    except (WeightsFormatError, ValueError, IndexError) as exc:
        try:
            arrays = _read_all_h5py(h5_bytes)
        except ImportError:
            raise WeightsFormatError(
                f"{exc}. Install h5py (pip install h5py) to read this file.") from exc

    out: dict[str, dict[str, np.ndarray]] = {}
    for name, cls, stem in _weighted_layers(config):
        try:
            kernel, bias = arrays[f"/layers/{stem}/vars/0"], arrays[f"/layers/{stem}/vars/1"]
        except KeyError as exc:
            raise WeightsFormatError(f"weights of layer {name!r} not found at /layers/{stem}") from exc
        kernel_ndim = 3 if cls == "Conv1D" else 2
        if kernel.ndim != kernel_ndim or bias.shape != (kernel.shape[-1],):
            raise WeightsFormatError(f"layer {name!r}: unexpected shapes {kernel.shape}, {bias.shape}")
        if not (np.isfinite(kernel).all() and np.isfinite(bias).all()):
            raise WeightsFormatError(f"layer {name!r}: weights contain NaN or Inf")
        out[name] = {"kernel": kernel, "bias": bias}
    return out


def main() -> int:
    if len(sys.argv) != 2:
        print(__doc__)
        return 2
    weights = load_keras_weights(sys.argv[1])
    n_w = n_b = 0
    for name, w in weights.items():
        print(f"{name:<6} kernel {str(w['kernel'].shape):<14} bias {w['bias'].shape}  "
              f"|kernel| max {float(np.abs(w['kernel']).max()):.4f}")
        n_w += w["kernel"].size
        n_b += w["bias"].size
    print(f"total {n_w:,} weights, {n_b} biases")
    return 0


if __name__ == "__main__":
    sys.exit(main())
