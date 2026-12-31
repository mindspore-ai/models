# Copyright 2026 Huawei Technologies Co., Ltd
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ============================================================================
"""Evaluation must reconstruct OctSqueeze output from the compressed file."""
import contextlib
import importlib.util
import io
import sys
import types
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def module(monkeypatch, name, **attrs):
    m = types.ModuleType(name)
    m.__dict__.update(attrs)
    monkeypatch.setitem(sys.modules, name, m)
    return m


class Output:
    def __init__(self, data):
        self.data = data

    def set_dtype(self, dtype):
        pass

    def asnumpy(self):
        return self.data


@pytest.fixture
def evaluation(tmp_path, monkeypatch):
    coding = load("octsqueeze_coding", ROOT / "third_party" / "arithmetic_coding_base.py")
    octree = load("octsqueeze_octree", ROOT / "src" / "tools" / "octree_base.py")
    state = {
        "streams": [[128]],
        "index": 0,
        "written": [],
        "replace": None,
        "input": tmp_path / "input",
        "compressed": tmp_path / "compressed",
        "recon": tmp_path / "recon",
    }
    for key in ("input", "compressed", "recon"):
        state[key].mkdir()

    points = np.array([[1.0, 1.0, 1.0]], dtype=np.float32)

    def feature_arrange(features, count):
        stream = state["streams"][state["index"]]
        state["index"] += 1
        n = len(stream)
        nodes = {key: np.zeros((n, 1), dtype=np.float32)
                 for key in ("cur_node", "parent1", "parent2", "parent3")}
        nodes["gt"] = np.array(stream, dtype=np.int64)
        return nodes

    def feature_extraction(tree):
        return []

    class Model:
        def __init__(self, net, metrics=None):
            pass

        def predict(self, feature):
            n = feature.shape[0]
            rng = np.random.RandomState(7)
            weights = rng.uniform(0.1, 1.0, size=(n, 256)).astype(np.float32)
            return Output(weights / weights.sum(axis=1, keepdims=True))

    # The fake softmax preserves the already normalized test probabilities.
    module(
        monkeypatch, "mindspore",
        Model=Model, context=types.SimpleNamespace(),
        load_checkpoint=lambda path: {},
        load_param_into_net=lambda net, params: None,
        ops=types.SimpleNamespace(Softmax=lambda: (lambda x: x)),
        Tensor=lambda x: x, float32=np.float32,
    )

    encoder_class = coding.ArithmeticEncoder

    class ReplacingEncoder(encoder_class):
        """Optionally replace the encoded symbols to prove where decoding reads."""
        index = 0

        def write(self, freqs, symbol):
            replacement = state["replace"]
            if replacement is not None:
                symbol = replacement[self.index]
                self.index += 1
            return super().write(freqs, symbol)

    codec = types.SimpleNamespace(**{
        name: getattr(coding, name)
        for name in dir(coding) if not name.startswith("__")
    })
    codec.ArithmeticEncoder = ReplacingEncoder

    module(monkeypatch, "third_party", arithmetic_coding_base=codec)
    module(monkeypatch, "process_data", feature_extraction=feature_extraction,
           feature_arrange=feature_arrange)
    src = module(monkeypatch, "src")
    src.__path__ = []
    module(monkeypatch, "src.dataset", normalization=lambda x: x)
    module(monkeypatch, "src.tools", __path__=[])
    module(monkeypatch, "src.tools.utils",
           bin_loader=lambda path: points.copy(),
           write_ply=lambda path, data: state["written"].append(data.copy()),
           chamfer_distance=lambda a, b: float(
               np.sum((a[:, :3].mean(axis=0) - b[:, :3].mean(axis=0)) ** 2)))

    def deserialize(values, depth, tree):
        values = list(values)
        state.setdefault("decoded", []).append([int(v) for v in values])
        return octree.deserialize_depth_first(iter(values), depth, tree)

    module(monkeypatch, "src.tools.octree_base",
           Octree=octree.Octree, deserialize_depth_first=deserialize)
    network = module(monkeypatch, "src.network", OctSqueezeNet=lambda: None)
    src.network = network

    spec = importlib.util.spec_from_file_location("octsqueeze_eval", ROOT / "eval.py")
    ev = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ev)
    ev.args = types.SimpleNamespace(
        model="unused", compression=str(state["compressed"]),
        recon=str(state["recon"]), test_dataset=str(state["input"]))
    state["module"] = ev
    state["octree"] = octree

    def run(stream, replace=None, frames=1):
        state["streams"] = [list(stream) for _ in range(frames)]
        state["index"] = 0
        state["replace"] = replace
        for i in range(frames):
            (state["input"] / f"{i}.bin").write_bytes(b"")
        with contextlib.redirect_stdout(io.StringIO()):
            # At this precision the root's occupied branches are leaves.
            return ev.compression_decompression_simulation(
                str(state["input"]), (2 ** 13 - 1) * 0.01)

    state["run"] = run
    return state


def test_round_trip_reconstructs_octree(evaluation):
    evaluation["run"]([1 + 128])
    assert evaluation["decoded"] == [[129]]
    assert len(evaluation["written"]) == 1
    assert evaluation["written"][0].shape[0] == 2


@pytest.mark.parametrize("original,encoded", [
    ([1], [128]),
    ([0], [255]),
    ([3], [4]),
])
def test_reconstruction_uses_compressed_symbols(evaluation, original, encoded):
    evaluation["run"](original, replace=encoded)
    assert evaluation["decoded"] == [encoded]


def test_every_occupancy_symbol_decodes(evaluation):
    coding = load("octsqueeze_coding_direct", ROOT / "third_party" / "arithmetic_coding_base.py")
    symbols = list(range(256))
    output = np.full((len(symbols), 256), 1.0 / 256, dtype=np.float32)
    path = evaluation["compressed"] / "all.bin"
    with open(str(path), "wb") as f:
        with contextlib.closing(coding.BitOutputStream(f)) as bitout:
            enc = coding.ArithmeticEncoder(32, bitout)
            for row, symbol in zip(output, symbols):
                label = np.ones(257)
                label[:256] += np.floor(row * 10000)
                enc.write(coding.SimpleFrequencyTable(label.astype(int)), symbol)
            enc.finish()
    decoded = evaluation["module"].decode_occupancy_stream(str(path), output)
    assert decoded.tolist() == symbols


def test_multiple_frames(evaluation):
    evaluation["run"]([2], frames=3)
    assert evaluation["decoded"] == [[2], [2], [2]]


def test_empty_decoder_input(evaluation):
    path = evaluation["compressed"] / "empty.bin"
    path.write_bytes(b"")
    decoded = evaluation["module"].decode_occupancy_stream(
        str(path), np.empty((0, 256), dtype=np.float32))
    assert decoded.tolist() == []


def test_missing_compressed_file(evaluation):
    with pytest.raises(FileNotFoundError):
        evaluation["module"].decode_occupancy_stream(
            str(evaluation["compressed"] / "missing.bin"),
            np.empty((1, 256), dtype=np.float32))
