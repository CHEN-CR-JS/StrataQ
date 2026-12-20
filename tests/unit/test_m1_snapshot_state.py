"""Unit tests for M1 Feature F5: Pure-Python .safetensors Codec, Snapshots & MemoryStatePool."""

from __future__ import annotations

import array
import hashlib
import json
import math
import re
import struct
from pathlib import Path
from typing import Any

import pytest

from strataq.config import StrataQConfig
from strataq.memory.state import (
    LayerMemoryState,
    MemoryStateError,
    MemoryStatePool,
    PoolCapacityError,
    SessionExistsError,
    SessionMemoryState,
    SessionNotFoundError,
    compute_layer_state_shape,
)
from strataq.snapshot import (
    MAX_HEADER_SIZE,
    SNAPSHOT_CODEC,
    SNAPSHOT_FORMAT,
    SafeTensorRecord,
    SnapshotError,
    compute_snapshot_identity,
    hash_tokenizer_template,
    inspect_memory_snapshot,
    load_memory_snapshot,
    pack_fp32_tensor,
    read_safetensors_file,
    read_safetensors_header,
    safetensor_record_to_torch,
    save_memory_snapshot,
    tensor_to_safetensor_record,
    unpack_fp32_tensor,
    write_safetensors_file,
)


def _write_raw_safetensors(path: Path, header_bytes: bytes, payload: bytes) -> None:
    path.write_bytes(struct.pack("<Q", len(header_bytes)) + header_bytes + payload)


def _make_tiny_config() -> StrataQConfig:
    cfg = StrataQConfig.from_json_file(
        Path(__file__).resolve().parents[2] / "configs" / "qwen4_tiny_synthetic_strataq.json"
    )
    return cfg


# ---------------------------------------------------------------------------
# Group 1: Low-Level .safetensors Binary Format & Alignment
# ---------------------------------------------------------------------------


def test_safetensors_binary_framing_and_8byte_alignment(tmp_path: Path) -> None:
    path = tmp_path / "mixed.safetensors"
    tensors = {
        "u8_vec": SafeTensorRecord("U8", (3,), bytes([1, 2, 3])),
        "f32_mat": SafeTensorRecord("F32", (2, 2), struct.pack("<4f", 1.5, -2.25, 0.0, 42.0)),
        "bf16_vec": SafeTensorRecord("BF16", (2,), bytes([0x00, 0x3F, 0x80, 0x3F])),
        "f16_vec": SafeTensorRecord("F16", (2,), bytes([0x00, 0x3C, 0x00, 0x40])),
        "i64_scalar": SafeTensorRecord("I64", (), struct.pack("<q", -123456789)),
    }
    meta = {"z_key": "last", "a_key": "first"}
    summary = write_safetensors_file(path, tensors, metadata=meta)

    raw = path.read_bytes()
    (header_len,) = struct.unpack("<Q", raw[:8])
    header_bytes = raw[8 : 8 + header_len]
    assert header_bytes[0] == 0x7B  # '{'
    assert (8 + header_len) % 8 == 0
    stripped = header_bytes.rstrip(b" ")
    assert all(b == 0x20 for b in header_bytes[len(stripped) :])

    # Verify metadata key order and tensor descending dtype-size order
    parsed = json.loads(header_bytes.decode("utf-8"))
    assert list(parsed["__metadata__"].keys()) == ["a_key", "z_key"]
    assert summary["tensor_names"] == ["i64_scalar", "f32_mat", "bf16_vec", "f16_vec", "u8_vec"]

    loaded, loaded_meta = read_safetensors_file(path)
    assert loaded_meta == meta
    assert set(loaded.keys()) == set(tensors.keys())
    for k, rec in tensors.items():
        assert loaded[k] == rec


def test_safetensors_empty_and_scalar_tensors(tmp_path: Path) -> None:
    empty_path = tmp_path / "empty.safetensors"
    s0 = write_safetensors_file(empty_path, {}, metadata={"k": "v"})
    assert s0["payload_bytes"] == 0
    recs0, meta0 = read_safetensors_file(empty_path)
    assert recs0 == {}
    assert meta0 == {"k": "v"}

    special_path = tmp_path / "special.safetensors"
    tensors = {
        "scalar": SafeTensorRecord("F32", (), struct.pack("<f", 3.25)),
        "zero_dim": SafeTensorRecord("F32", (2, 0, 4), b""),
    }
    write_safetensors_file(special_path, tensors)
    recs, _ = read_safetensors_file(special_path)
    assert recs["scalar"] == tensors["scalar"]
    assert recs["zero_dim"] == tensors["zero_dim"]
    assert unpack_fp32_tensor((), recs["scalar"].data) == pytest.approx(3.25)
    assert unpack_fp32_tensor((2, 0, 4), recs["zero_dim"].data) == [[], []]


def test_safetensors_out_of_order_header_entries_accepted(tmp_path: Path) -> None:
    path = tmp_path / "out_of_order.safetensors"
    # JSON lists 'a' before 'b', but 'b' sits at [0, 8] and 'a' sits at [8, 16]
    header = json.dumps(
        {
            "a": {"dtype": "F32", "shape": [2], "data_offsets": [8, 16]},
            "b": {"dtype": "F32", "shape": [2], "data_offsets": [0, 8]},
        },
        separators=(",", ":"),
    ).encode("utf-8")
    payload = struct.pack("<2f", 10.0, 20.0) + struct.pack("<2f", 30.0, 40.0)
    _write_raw_safetensors(path, header, payload)

    recs, _ = read_safetensors_file(path)
    assert unpack_fp32_tensor(recs["b"].shape, recs["b"].data) == [10.0, 20.0]
    assert unpack_fp32_tensor(recs["a"].shape, recs["a"].data) == [30.0, 40.0]


def test_safetensors_atomic_write_preserves_existing_on_failure(tmp_path: Path) -> None:
    path = tmp_path / "snap.safetensors"
    cfg = _make_tiny_config()
    ident = compute_snapshot_identity(cfg)
    good_state = [[[[1.0, 2.0], [3.0, 4.0]]]]
    save_memory_snapshot(path, {3: good_state}, ident)
    original_bytes = path.read_bytes()

    # Attempt to overwrite with NaN -> must fail before touching original file
    bad_state = [[[[float("nan"), 2.0], [3.0, 4.0]]]]
    with pytest.raises(SnapshotError):
        save_memory_snapshot(path, {3: bad_state}, ident)

    assert path.read_bytes() == original_bytes
    assert [p.name for p in tmp_path.iterdir()] == ["snap.safetensors"]


# ---------------------------------------------------------------------------
# Group 2: memt-memory-v1 Round-Trip & Canonical Shapes
# ---------------------------------------------------------------------------


def test_memory_snapshot_empty_session_roundtrip(tmp_path: Path) -> None:
    path = tmp_path / "empty_mem.safetensors"
    ident = "a" * 64
    summary = save_memory_snapshot(path, {}, ident)
    assert summary["payload_bytes"] == 0
    assert summary["format"] == SNAPSHOT_FORMAT
    assert summary["codec"] == SNAPSHOT_CODEC
    assert summary["layers"] == []

    states, meta = load_memory_snapshot(path, expected_identity=ident)
    assert states == {}
    assert meta == {"format": SNAPSHOT_FORMAT, "identity": ident, "codec": SNAPSHOT_CODEC}


def test_memory_snapshot_single_and_multi_layer_nested_list_roundtrip(tmp_path: Path) -> None:
    path = tmp_path / "multi.safetensors"
    ident = "b" * 64
    subnormal = struct.unpack("<f", struct.pack("<I", 1))[0]
    layer3 = [[[[1.25, -0.0, subnormal, -7.5] for _ in range(4)] for _ in range(2)]]
    layer7 = [[[[-3.5, 2.5, 0.125, 9.0] for _ in range(4)] for _ in range(2)]]
    layer11 = [[[[0.0, 1.0, -1.0, 0.5] for _ in range(4)] for _ in range(2)]]

    save_memory_snapshot(path, {11: layer11, 3: layer3, 7: layer7}, ident)
    loaded, meta = load_memory_snapshot(path, expected_identity=ident)
    assert list(loaded.keys()) == [3, 7, 11]
    assert meta["format"] == SNAPSHOT_FORMAT

    for layer_idx, expected in ((3, layer3), (7, layer7), (11, layer11)):
        shape, raw = loaded[layer_idx]
        assert shape == (1, 2, 4, 4)
        unpacked = unpack_fp32_tensor(shape, raw, as_torch=False)
        assert unpacked == expected
        # Verify signed -0.0 preservation on layer 3
        if layer_idx == 3:
            assert math.copysign(1.0, unpacked[0][0][0][1]) == -1.0


def test_memory_snapshot_mos_5d_roundtrip_and_e1_5d_rejection(tmp_path: Path) -> None:
    path = tmp_path / "mos.safetensors"
    ident = "c" * 64
    mos_data = [
        [[[[float(e + h + k + v) for v in range(2)] for k in range(2)] for h in range(2)] for e in range(4)]
    ]
    save_memory_snapshot(path, {3: mos_data}, ident)
    loaded, _ = load_memory_snapshot(path, expected_identity=ident)
    shape, raw = loaded[3]
    assert shape == (1, 4, 2, 2, 2)
    assert unpack_fp32_tensor(shape, raw) == mos_data

    # 5D with E=1 is non-canonical and MUST be rejected
    bad_5d = [[[[[1.0, 2.0], [3.0, 4.0]]]]]
    with pytest.raises(SnapshotError, match="5D MoS"):
        save_memory_snapshot(tmp_path / "bad5d.safetensors", {3: bad_5d}, ident)


def test_memory_snapshot_packed_tuple_and_array_deterministic_hash(tmp_path: Path) -> None:
    ident = "d" * 64
    arr = array.array("f", [float(i) * 0.25 for i in range(16)])
    raw_bytes = arr.tobytes()
    p1 = tmp_path / "p1.safetensors"
    p2 = tmp_path / "p2.safetensors"
    p3 = tmp_path / "p3.safetensors"

    save_memory_snapshot(p1, {3: ((1, 1, 4, 4), raw_bytes), 7: ((1, 1, 4, 4), bytearray(raw_bytes))}, ident)
    save_memory_snapshot(p2, {7: ((1, 1, 4, 4), arr), 3: ((1, 1, 4, 4), memoryview(raw_bytes))}, ident)
    save_memory_snapshot(p3, {3: unpack_fp32_tensor((1, 1, 4, 4), raw_bytes), 7: unpack_fp32_tensor((1, 1, 4, 4), raw_bytes)}, ident)

    h1 = hashlib.sha256(p1.read_bytes()).hexdigest()
    h2 = hashlib.sha256(p2.read_bytes()).hexdigest()
    h3 = hashlib.sha256(p3.read_bytes()).hexdigest()
    assert h1 == h2 == h3


def test_memory_snapshot_canonical_40mib_roundtrip_and_inspect(tmp_path: Path) -> None:
    cfg = StrataQConfig()
    pool = MemoryStatePool(cfg, max_sessions=2)
    s1 = pool.allocate("sess-1")
    assert s1.state_bytes_fp32() == 41_943_040
    assert s1.resident_bytes() == 0

    s1.layer(3).set_value((0, 0, 0, 0), 3.125)
    s1.layer(39).set_value((0, 15, 255, 255), -7.5)
    s1.mark_committed(num_tokens=2048)
    assert s1.resident_bytes() == 2 * 4_194_304

    snap_path = tmp_path / "canonical_40mib.safetensors"
    summary = pool.export_snapshot("sess-1", snap_path)
    assert summary["payload_bytes"] == 41_943_040
    assert summary["layers"] == [3, 7, 11, 15, 19, 23, 27, 31, 35, 39]

    ident = compute_snapshot_identity(cfg)
    info = inspect_memory_snapshot(snap_path, expected_identity=ident)
    assert info["num_layers"] == 10
    assert info["payload_bytes"] == 41_943_040
    assert info["payload_mib"] == 40.0
    assert info["is_empty"] is False

    s2 = pool.allocate("sess-2")
    pool.import_snapshot("sess-2", snap_path, expected_identity=ident)
    assert s2.layer(3).get_value((0, 0, 0, 0)) == pytest.approx(3.125)
    assert s2.layer(39).get_value((0, 15, 255, 255)) == pytest.approx(-7.5)
    assert s2.layer(7).is_materialized is False
    assert s2.resident_bytes() == 2 * 4_194_304


def test_memory_snapshot_extra_metadata_and_reserved_key_guard(tmp_path: Path) -> None:
    ident = "e" * 64
    path = tmp_path / "meta.safetensors"
    save_memory_snapshot(path, {}, ident, extra_metadata={"session": "demo", "step": "10"})
    _, meta = load_memory_snapshot(path, expected_identity=ident)
    assert meta["session"] == "demo"
    assert meta["step"] == "10"

    for reserved in ("format", "identity", "codec"):
        with pytest.raises(SnapshotError, match="reserved"):
            save_memory_snapshot(path, {}, ident, extra_metadata={reserved: "override"})


# ---------------------------------------------------------------------------
# Group 3: compute_snapshot_identity Determinism & Sensitivity
# ---------------------------------------------------------------------------


def test_snapshot_identity_determinism_and_template_hash() -> None:
    cfg1 = StrataQConfig()
    cfg2 = StrataQConfig.from_dict(json.loads(json.dumps(cfg1.to_dict())))
    t_hash = hash_tokenizer_template("{% for m in messages %}{{ m.content }}{% endfor %}")
    assert re.fullmatch(r"[0-9a-f]{64}", t_hash)
    assert hash_tokenizer_template(None) == ""
    assert hash_tokenizer_template("") == ""

    d1 = compute_snapshot_identity(cfg1, tokenizer_template_sha256=t_hash)
    d2 = compute_snapshot_identity(cfg2, tokenizer_template_sha256=t_hash)
    assert d1 == d2
    assert re.fullmatch(r"[0-9a-f]{64}", d1)


@pytest.mark.parametrize(
    ("mutator",),
    [
        (lambda c: setattr(c, "model_type", "other"),),
        (lambda c: setattr(c, "architectures", ("OtherArch",)),),
        (lambda c: setattr(c.backbone, "model_type", "other"),),
        (lambda c: setattr(c.backbone, "text_model_type", "other"),),
        (lambda c: setattr(c.backbone, "hidden_size", 4096),),
        (lambda c: setattr(c.backbone, "num_hidden_layers", 44),),
        (lambda c: setattr(c.backbone, "vocab_size", 250_000),),
        (lambda c: setattr(c.backbone, "hc_count", 2),),
        (lambda c: setattr(c.backbone, "ple_layer_ids", (2, 6)),),
        (lambda c: setattr(c.strataq, "memory_layer_indices", (3, 7)),),
        (lambda c: setattr(c.strataq, "num_heads", 8),),
        (lambda c: setattr(c.strataq, "head_dim", 128),),
        (lambda c: setattr(c.strataq, "gate_rank", 128),),
        (lambda c: setattr(c.strataq, "num_memory_experts", 2),),
        (lambda c: setattr(c.strataq, "gdn_version", "other"),),
        (lambda c: setattr(c.strataq, "stable_gdn2_sqrt_erase_gate", False),),
        (lambda c: setattr(c.strataq, "output_gate_type", "gelu"),),
        (lambda c: setattr(c.strataq, "output_gate_softcap_limit", 4.0),),
        (lambda c: setattr(c.strataq, "linear_attention_state_policy", "other"),),
    ],
)
def test_snapshot_identity_sensitivity_all_bound_fields(mutator: Any) -> None:
    base_cfg = StrataQConfig()
    base_id = compute_snapshot_identity(base_cfg)

    mut_cfg = StrataQConfig.from_dict(base_cfg.to_dict())
    mutator(mut_cfg)
    assert compute_snapshot_identity(mut_cfg) != base_id

    # Template hash sensitivity
    assert compute_snapshot_identity(base_cfg, tokenizer_template_sha256="abc") != base_id


def test_snapshot_identity_invariant_to_runtime_deployment_knobs() -> None:
    cfg1 = StrataQConfig()
    id1 = compute_snapshot_identity(cfg1)

    cfg2 = StrataQConfig.from_dict(cfg1.to_dict())
    cfg2.backbone_precision = "fp8"
    cfg2.ple_device = "cuda"
    cfg2.ple_precision = "fp8"
    cfg2.sharded_ple_loader = False
    cfg2.backbone.attn_implementation = "eager"
    cfg2.strataq.window_steps = 4
    assert compute_snapshot_identity(cfg2) == id1


# ---------------------------------------------------------------------------
# Group 4: Corruption & Adversarial Rejection Tests
# ---------------------------------------------------------------------------


def test_corrupt_nonexistent_and_directory_paths(tmp_path: Path) -> None:
    with pytest.raises(SnapshotError):
        load_memory_snapshot(tmp_path / "missing.safetensors")
    with pytest.raises(SnapshotError):
        read_safetensors_header(tmp_path)


def test_corrupt_truncated_headers_and_zero_length(tmp_path: Path) -> None:
    for idx, content in enumerate(
        [
            b"",
            b"\x01\x02\x03\x04\x05\x06\x07",
            struct.pack("<Q", 0),
            struct.pack("<Q", 100) + b"{}",
            struct.pack("<Q", MAX_HEADER_SIZE + 1) + b"{}",
            struct.pack("<Q", (1 << 64) - 1) + b"{}",
        ]
    ):
        p = tmp_path / f"trunc_{idx}.safetensors"
        p.write_bytes(content)
        with pytest.raises(SnapshotError):
            read_safetensors_file(p)


def test_corrupt_header_encoding_and_json(tmp_path: Path) -> None:
    bad_headers = [
        b" {}",  # leading space
        b"\xef\xbb\xbf{}",  # UTF-8 BOM
        b"{\xff\xfe}",  # invalid UTF-8
        b"{not json",
        b"[]",
        b'{"a":{"dtype":"F32","shape":[1],"data_offsets":[0,4]},"a":{"dtype":"F32","shape":[1],"data_offsets":[0,4]}}',
        b'{"__metadata__":{"x":"1"},"a":{"dtype":"F32","shape":[NaN],"data_offsets":[0,4]}}',
        b'{"__metadata__":{"format":123}}',
        b'{"__metadata__":null}',
        b'{"__metadata__":[]}',
    ]
    for idx, hdr in enumerate(bad_headers):
        p = tmp_path / f"hdr_{idx}.safetensors"
        _write_raw_safetensors(p, hdr, b"")
        with pytest.raises(SnapshotError):
            read_safetensors_file(p)


def test_corrupt_offsets_and_payload_bounds(tmp_path: Path) -> None:
    cases: list[tuple[dict[str, Any], bytes]] = [
        # Overlapping offsets
        (
            {
                "a": {"dtype": "F32", "shape": [2], "data_offsets": [0, 8]},
                "b": {"dtype": "F32", "shape": [2], "data_offsets": [4, 12]},
            },
            b"\x00" * 12,
        ),
        # Gapped offsets
        (
            {
                "a": {"dtype": "F32", "shape": [2], "data_offsets": [0, 8]},
                "b": {"dtype": "F32", "shape": [2], "data_offsets": [12, 20]},
            },
            b"\x00" * 20,
        ),
        # Non-zero start
        ({"a": {"dtype": "F32", "shape": [2], "data_offsets": [4, 12]}}, b"\x00" * 12),
        # Inverted offsets
        ({"a": {"dtype": "F32", "shape": [2], "data_offsets": [8, 4]}}, b"\x00" * 8),
        # Span mismatch vs shape
        ({"a": {"dtype": "F32", "shape": [2], "data_offsets": [0, 4]}}, b"\x00" * 4),
        # Truncated payload
        ({"a": {"dtype": "F32", "shape": [2], "data_offsets": [0, 8]}}, b"\x00" * 7),
        # Trailing garbage (non-empty & empty)
        ({"a": {"dtype": "F32", "shape": [2], "data_offsets": [0, 8]}}, b"\x00" * 9),
        ({}, b"\x00"),
        # Overflow dims (with and without zero dim)
        ({"a": {"dtype": "F32", "shape": [1 << 60, 1 << 60], "data_offsets": [0, 0]}}, b""),
        ({"a": {"dtype": "F32", "shape": [1 << 60, 1 << 60, 0], "data_offsets": [0, 0]}}, b""),
        # Negative / bool dim / unknown dtype
        ({"a": {"dtype": "F32", "shape": [-1, 2], "data_offsets": [0, 0]}}, b""),
        ({"a": {"dtype": "F32", "shape": [True, 2], "data_offsets": [0, 8]}}, b"\x00" * 8),
        ({"a": {"dtype": "F128", "shape": [1], "data_offsets": [0, 16]}}, b"\x00" * 16),
    ]
    for idx, (hdr_obj, payload) in enumerate(cases):
        p = tmp_path / f"off_{idx}.safetensors"
        hdr = json.dumps(hdr_obj, separators=(",", ":")).encode("utf-8")
        _write_raw_safetensors(p, hdr, payload)
        with pytest.raises(SnapshotError):
            read_safetensors_file(p)


def test_corrupt_memt_semantics_and_nonfinite_guards(tmp_path: Path) -> None:
    ident = "f" * 64
    zero_16 = b"\x00" * 16

    # Bad metadata combinations
    bad_metas = [
        {"identity": ident},
        {"format": "strataq-memory-v2", "identity": ident},
        {"format": "memt-memory-v2", "identity": ident},
        {"format": SNAPSHOT_FORMAT},
        {"format": SNAPSHOT_FORMAT, "identity": "   "},
        {"format": SNAPSHOT_FORMAT, "identity": ident, "codec": "wrong-codec"},
        {"format": SNAPSHOT_FORMAT, "identity": ident, "codec": ""},
    ]
    for idx, meta in enumerate(bad_metas):
        p = tmp_path / f"meta_{idx}.safetensors"
        write_safetensors_file(p, {}, metadata=meta)
        with pytest.raises(SnapshotError):
            load_memory_snapshot(p)

    # Identity mismatch
    ok_path = tmp_path / "ok.safetensors"
    save_memory_snapshot(ok_path, {}, ident)
    with pytest.raises(SnapshotError, match="identity mismatch"):
        load_memory_snapshot(ok_path, expected_identity="0" * 64)

    # Wrong dtype
    bf16_path = tmp_path / "bf16.safetensors"
    write_safetensors_file(
        bf16_path,
        {"memory.3": SafeTensorRecord("BF16", (1, 1, 2, 2), b"\x00" * 8)},
        metadata={"format": SNAPSHOT_FORMAT, "identity": ident, "codec": SNAPSHOT_CODEC},
    )
    with pytest.raises(SnapshotError, match="F32"):
        load_memory_snapshot(bf16_path)

    # Invalid keys (including leading zeros and Arabic-Indic digit '٣')
    for idx, bad_key in enumerate(["layer.3", "memory.-1", "memory.03", "memory.\u0663", "memory.3.bias"]):
        kp = tmp_path / f"key_{idx}.safetensors"
        write_safetensors_file(
            kp,
            {bad_key: SafeTensorRecord("F32", (1, 1, 2, 2), zero_16)},
            metadata={"format": SNAPSHOT_FORMAT, "identity": ident, "codec": SNAPSHOT_CODEC},
        )
        with pytest.raises(SnapshotError, match="key"):
            load_memory_snapshot(kp)

    # Invalid memory shapes
    for idx, bad_shape in enumerate([(1, 2, 2), (1, 1, 1, 1, 2, 2), (2, 1, 2, 2), (1, 0, 2, 2), (1, 1, 1, 2, 2)]):
        sp = tmp_path / f"shape_{idx}.safetensors"
        nbytes = math.prod(bad_shape) * 4
        write_safetensors_file(
            sp,
            {"memory.3": SafeTensorRecord("F32", bad_shape, b"\x00" * nbytes)},
            metadata={"format": SNAPSHOT_FORMAT, "identity": ident, "codec": SNAPSHOT_CODEC},
        )
        with pytest.raises(SnapshotError):
            load_memory_snapshot(sp)

    # NaN / +Inf / -Inf rejected when check_finite=True, allowed when check_finite=False
    for idx, bad_float in enumerate([float("nan"), float("inf"), float("-inf")]):
        np_path = tmp_path / f"nonfin_{idx}.safetensors"
        raw_nf = struct.pack("<4f", bad_float, 0.0, 0.0, 0.0)
        with pytest.raises(SnapshotError, match="Non-finite"):
            save_memory_snapshot(np_path, {3: ((1, 1, 2, 2), raw_nf)}, ident, check_finite=True)
        save_memory_snapshot(np_path, {3: ((1, 1, 2, 2), raw_nf)}, ident, check_finite=False)
        with pytest.raises(SnapshotError, match="Non-finite"):
            load_memory_snapshot(np_path, check_finite=True)
        loaded_nf, _ = load_memory_snapshot(np_path, check_finite=False)
        assert loaded_nf[3][1] == raw_nf

    # Ragged list and boolean element rejection
    with pytest.raises(SnapshotError):
        pack_fp32_tensor([[1.0, 2.0], [3.0]])
    with pytest.raises(SnapshotError):
        pack_fp32_tensor([[[[True, 0.0], [0.0, 0.0]]]])


# ---------------------------------------------------------------------------
# Group 5: LayerMemoryState, SessionMemoryState & MemoryStatePool
# ---------------------------------------------------------------------------


def test_state_canonical_40mib_and_mos_accounting() -> None:
    cfg = StrataQConfig()
    assert compute_layer_state_shape(cfg) == (1, 16, 256, 256)
    sess = SessionMemoryState("s0", cfg)
    assert sess.state_bytes_fp32() == 41_943_040
    assert sess.resident_bytes() == 0
    assert sess.is_empty() is True
    assert sess.layer(3).get_value((0, 0, 0, 0)) == 0.0
    assert sess.layer(3).is_materialized is False

    sess.layer(3).set_value((0, 2, 5, 7), 1.5)
    assert sess.layer(3).is_materialized is True
    assert sess.resident_bytes() == 4_194_304
    assert sess.layer(3).l2_norm() == pytest.approx(1.5)

    cfg_mos = StrataQConfig.from_dict(cfg.to_dict())
    cfg_mos.strataq.num_memory_experts = 4
    assert compute_layer_state_shape(cfg_mos) == (1, 4, 16, 256, 256)
    sess_mos = SessionMemoryState("mos", cfg_mos)
    assert sess_mos.state_bytes_fp32() == 167_772_160
    assert sess_mos.resident_bytes() == 0


def test_pool_lifecycle_capacity_clone_reset_release() -> None:
    cfg = _make_tiny_config()
    pool = MemoryStatePool(cfg, max_sessions=2)
    assert pool.state_bytes_per_session() == 65_536

    s1 = pool.allocate("alpha")
    s1.layer(3).set_value((0, 1, 2, 3), 2.5)
    s1.mark_committed(num_tokens=128)
    assert "alpha" in pool and pool.has("alpha") and len(pool) == 1

    with pytest.raises(SessionExistsError):
        pool.allocate("alpha")

    s2 = pool.clone("alpha", "beta")
    assert s2.layer(3).get_value((0, 1, 2, 3)) == pytest.approx(2.5)
    assert s2.commit_count == 1 and s2.committed_tokens == 128

    # Mutating clone must not affect source
    s2.layer(3).set_value((0, 1, 2, 3), -9.0)
    assert s1.layer(3).get_value((0, 1, 2, 3)) == pytest.approx(2.5)

    with pytest.raises(PoolCapacityError):
        pool.allocate("gamma")

    stats = pool.capacity_stats()
    assert stats["active_sessions"] == 2
    assert stats["available_slots"] == 0
    assert stats["session_ids"] == ["alpha", "beta"]

    prev_epoch = s1.epoch
    pool.reset("alpha")
    assert s1.is_empty() is True
    assert s1.epoch == prev_epoch + 1
    assert s1.layer(3).get_value((0, 1, 2, 3)) == 0.0

    pool.release("beta")
    assert len(pool) == 1
    with pytest.raises(SessionNotFoundError):
        pool.get("beta")

    pool.allocate("gamma")
    assert pool.list_sessions() == ["alpha", "gamma"]
    pool.clear()
    assert len(pool) == 0


def test_pool_snapshot_export_import_and_transactional_rollback(tmp_path: Path) -> None:
    cfg = _make_tiny_config()
    pool = MemoryStatePool(cfg, max_sessions=3)
    s_empty = pool.allocate("empty")
    s_src = pool.allocate("src")
    s_dst = pool.allocate("dst")

    s_src.layer(3).set_value((0, 0, 1, 2), 4.25)
    s_src.mark_committed(num_tokens=64)
    s_dst.layer(3).set_value((0, 0, 1, 2), 99.0)
    s_dst.mark_committed(num_tokens=32)

    # Export empty session -> importing resets populated target cleanly
    empty_snap = tmp_path / "empty.safetensors"
    pool.export_snapshot("empty", empty_snap)
    assert s_empty.is_empty() is True

    # Export populated session -> import into fresh session
    pop_snap = tmp_path / "pop.safetensors"
    pool.export_snapshot("src", pop_snap)
    ident = compute_snapshot_identity(cfg)

    # Snapshot with wrong identity must fail and leave s_dst 100% unchanged!
    dst_epoch_before = s_dst.epoch
    dst_commits_before = s_dst.commit_count
    with pytest.raises(SnapshotError, match="identity mismatch"):
        pool.import_snapshot("dst", pop_snap, expected_identity="0" * 64)
    assert s_dst.layer(3).get_value((0, 0, 1, 2)) == pytest.approx(99.0)
    assert s_dst.epoch == dst_epoch_before
    assert s_dst.commit_count == dst_commits_before

    # Snapshot with unexpected extra layer must fail transactionally
    extra_snap = tmp_path / "extra_layer.safetensors"
    save_memory_snapshot(
        extra_snap,
        {3: s_src.layer(3), 7: s_src.layer(3)},
        ident,
    )
    with pytest.raises(SnapshotError, match="unexpected memory layers"):
        pool.import_snapshot("dst", extra_snap, expected_identity=ident)
    assert s_dst.layer(3).get_value((0, 0, 1, 2)) == pytest.approx(99.0)
    assert s_dst.epoch == dst_epoch_before

    # Snapshot with mismatched tensor shape must fail transactionally
    wrong_shape_snap = tmp_path / "wrong_shape.safetensors"
    save_memory_snapshot(wrong_shape_snap, {3: [[[[1.0, 2.0], [3.0, 4.0]]]]}, ident)
    with pytest.raises(SnapshotError, match="shape"):
        pool.import_snapshot("dst", wrong_shape_snap, expected_identity=ident)
    assert s_dst.layer(3).get_value((0, 0, 1, 2)) == pytest.approx(99.0)
    assert s_dst.epoch == dst_epoch_before

    # Valid import succeeds and restores exact sentinel
    pool.import_snapshot("dst", pop_snap, expected_identity=ident)
    assert s_dst.layer(3).get_value((0, 0, 1, 2)) == pytest.approx(4.25)
    assert s_dst.epoch == dst_epoch_before + 1

    # Empty snapshot import resets target cleanly
    pool.import_snapshot("dst", empty_snap, expected_identity=ident)
    assert s_dst.is_empty() is True
    assert s_dst.layer(3).get_value((0, 0, 1, 2)) == 0.0


def test_torch_backend_missing_raises_clear_import_error() -> None:
    try:
        import torch  # noqa: F401

        pytest.skip("torch is installed; missing-torch guard test applies to CPU-only DevBox")
    except ImportError:
        pass

    with pytest.raises(ImportError, match="PyTorch"):
        LayerMemoryState(layer_idx=3, shape=(1, 2, 4, 4), backend="torch")
    with pytest.raises(ImportError, match="PyTorch"):
        unpack_fp32_tensor((1, 2, 2, 2), b"\x00" * 32, as_torch=True)
    with pytest.raises(MemoryStateError):
        LayerMemoryState(layer_idx=-1, shape=(1, 2, 4, 4), backend="python")


# ---------------------------------------------------------------------------
# Group 6: PyTorch Integration (skipped cleanly on CPU-only DevBox)
# ---------------------------------------------------------------------------


@pytest.mark.torch
def test_torch_snapshot_and_pool_roundtrip(tmp_path: Path) -> None:
    torch = pytest.importorskip("torch")
    cfg = _make_tiny_config()
    ident = compute_snapshot_identity(cfg)

    # Non-contiguous slice & BF16 -> FP32 coercion round-trip
    base = torch.randn((2, 4, 64, 64), dtype=torch.bfloat16)
    non_contig = base[1:2, :, ::1, :].transpose(-1, -2)
    path = tmp_path / "torch_snap.safetensors"
    save_memory_snapshot(path, {3: non_contig}, ident)

    loaded, _ = load_memory_snapshot(path, expected_identity=ident)
    shape, raw = loaded[3]
    restored = unpack_fp32_tensor(shape, raw, as_torch=True)
    assert restored.dtype == torch.float32
    assert torch.equal(restored, non_contig.to(torch.float32).contiguous())

    # General record bridge for F32, BF16, F16, I64, and empty tensor
    for ten in (
        torch.randn((3, 4), dtype=torch.float32),
        torch.randn((3, 4), dtype=torch.bfloat16),
        torch.randn((3, 4), dtype=torch.float16),
        torch.tensor([[1, -2], [3, 4]], dtype=torch.int64),
        torch.empty((0, 4), dtype=torch.float32),
    ):
        rec = tensor_to_safetensor_record(ten)
        back = safetensor_record_to_torch(rec)
        assert back.dtype == ten.dtype
        assert back.shape == ten.shape
        assert torch.equal(back, ten)

    # Pool in-place reset (preserving data_ptr) + cross-backend portability
    t_pool = MemoryStatePool(cfg, max_sessions=2, default_backend="torch")
    ts1 = t_pool.allocate("t1")
    ptr_before = ts1.layer(3).as_torch().data_ptr()
    ts1.layer(3).set_value((0, 0, 1, 1), 6.5)
    ts1.mark_committed(10)
    snap_cross = tmp_path / "cross.safetensors"
    t_pool.export_snapshot("t1", snap_cross)

    p_pool = MemoryStatePool(cfg, max_sessions=2, default_backend="python")
    ps1 = p_pool.allocate("p1")
    p_pool.import_snapshot("p1", snap_cross, expected_identity=ident)
    assert ps1.layer(3).get_value((0, 0, 1, 1)) == pytest.approx(6.5)

    t_pool.reset("t1")
    assert ts1.layer(3).as_torch().data_ptr() == ptr_before
    assert ts1.layer(3).is_all_zero() is True


# ---------------------------------------------------------------------------
# Group 7: Iteration 2 Hardening Regression Tests
# ---------------------------------------------------------------------------


def test_memoryview_typed_and_strided_normalization_across_codec_and_state(
    tmp_path: Path,
) -> None:
    from strataq.snapshot import _byteswap_copy, _swap_unit_bytes

    # 1. Typed memoryview(array('H', ...)) has len == 4, nbytes == 8 -> must NOT silently corrupt
    mv_u16 = memoryview(array.array("H", [1, 2, 3, 4]))
    assert len(mv_u16) == 4 and mv_u16.nbytes == 8
    bad_path = tmp_path / "wrong_len.safetensors"
    with pytest.raises(SnapshotError, match="byte length"):
        write_safetensors_file(bad_path, {"t": ("U8", (4,), mv_u16)})

    ok_path = tmp_path / "ok_u16.safetensors"
    info = write_safetensors_file(ok_path, {"t": ("U16", (4,), mv_u16)})
    assert info["payload_bytes"] == 8
    recs, _ = read_safetensors_file(ok_path)
    assert recs["t"].data == mv_u16.tobytes()

    # 2. Typed FP32 memoryview works seamlessly in write, pack, unpack, and LayerMemoryState
    vals = [1.25, -2.5, 3.75, 0.5]
    mv_f32 = memoryview(array.array("f", vals))
    assert len(mv_f32) == 4 and mv_f32.nbytes == 16
    assert unpack_fp32_tensor((2, 2), mv_f32) == [[1.25, -2.5], [3.75, 0.5]]

    packed_shape, packed_raw = pack_fp32_tensor(((1, 1, 2, 2), mv_f32))
    assert packed_shape == (1, 1, 2, 2)
    assert len(packed_raw) == 16

    ls = LayerMemoryState(3, (1, 1, 2, 2))
    ls.load_from_fp32_bytes(mv_f32)
    assert ls.get_value((0, 0, 0, 0)) == pytest.approx(1.25)
    assert ls.get_value((0, 0, 1, 1)) == pytest.approx(0.5)

    # 3. Strided non-contiguous memoryview works cleanly without BufferError/TypeError
    raw_even = bytearray(32)
    packed_vals = struct.pack("<4f", 1.0, 2.0, 3.0, 4.0)
    for idx, b in enumerate(packed_vals):
        raw_even[2 * idx] = b
    mv_strided = memoryview(raw_even)[::2]
    assert not mv_strided.c_contiguous
    assert unpack_fp32_tensor((2, 2), mv_strided) == [[1.0, 2.0], [3.0, 4.0]]

    ls_strided = LayerMemoryState(3, (1, 1, 2, 2))
    ls_strided.load_from_fp32_bytes(mv_strided)
    assert ls_strided.get_value((0, 0, 1, 0)) == pytest.approx(3.0)

    strided_path = tmp_path / "strided.safetensors"
    write_safetensors_file(strided_path, {"t": ("F32", (2, 2), mv_strided)})
    strided_recs, _ = read_safetensors_file(strided_path)
    assert unpack_fp32_tensor((2, 2), strided_recs["t"].data) == [[1.0, 2.0], [3.0, 4.0]]

    # 4. Released memoryview and non-buffer types raise SnapshotError / MemoryStateError cleanly
    mv_rel = memoryview(bytearray(16))
    mv_rel.release()
    with pytest.raises(SnapshotError):
        unpack_fp32_tensor((2, 2), mv_rel)
    with pytest.raises(MemoryStateError):
        ls.load_from_fp32_bytes(mv_rel)
    with pytest.raises(MemoryStateError):
        ls.load_from_fp32_bytes("not-bytes")  # type: ignore[arg-type]

    # 5. C64 big-endian swap unit is 4 bytes (two float32s), not 8 bytes
    assert _swap_unit_bytes("C64") == 4
    c64_le = struct.pack("<2f", 1.5, -2.25)
    c64_swapped = _byteswap_copy(c64_le, _swap_unit_bytes("C64"))
    assert c64_swapped == struct.pack(">2f", 1.5, -2.25)


def test_layer_is_all_zero_materialized_neg_zero_and_session_stats(tmp_path: Path) -> None:
    # Materialized even-numel canonical layer must NOT crash with TypeError
    cfg = StrataQConfig()
    pool = MemoryStatePool(cfg, max_sessions=2)
    sess = pool.allocate("s1")
    sess.layer(3).set_value((0, 0, 0, 0), 1.0)
    assert sess.layer(3).is_all_zero() is False
    assert sess.is_empty() is False
    st = sess.stats()
    assert st["is_empty"] is False
    assert st["has_written"] is False

    # Export works even when layer was mutated directly before mark_committed()
    snap = tmp_path / "direct_write.safetensors"
    summary = pool.export_snapshot("s1", snap)
    assert summary["layers"] == [3, 7, 11, 15, 19, 23, 27, 31, 35, 39]

    # Materialized all-zero via as_array() returns True cleanly
    sess.layer(7).as_array()
    assert sess.layer(7).is_materialized is True
    assert sess.layer(7).is_all_zero() is True

    # -0.0 consistency across even-numel (nbytes % 8 == 0) and odd-numel (nbytes % 8 == 4)
    ls_even = LayerMemoryState(3, (1, 1, 2, 2))  # 16 bytes
    ls_even.set_value((0, 0, 0, 0), -0.0)
    assert ls_even.is_materialized is True
    assert ls_even.is_all_zero() is True

    ls_odd = LayerMemoryState(3, (1, 1, 1, 3))  # 12 bytes
    ls_odd.set_value((0, 0, 0, 0), -0.0)
    assert ls_odd.is_materialized is True
    assert ls_odd.is_all_zero() is True


def test_layer_set_value_fp32_overflow_guard_no_mutation() -> None:
    ls = LayerMemoryState(3, (1, 1, 2, 2))
    for bad_val in (1e300, -1e300, 1e39, 3.5e38, float("inf"), float("-inf"), float("nan"), True):
        with pytest.raises(MemoryStateError):
            ls.set_value((0, 0, 0, 0), bad_val)
    assert ls.is_materialized is False
    assert ls.get_value((0, 0, 0, 0)) == 0.0

    # Exact FP32 finite max is accepted
    fp32_max = 3.4028234663852886e38
    ls.set_value((0, 0, 0, 0), fp32_max)
    assert math.isfinite(ls.get_value((0, 0, 0, 0)))

    # Attempting overflow on an already-materialized layer preserves existing value
    with pytest.raises(MemoryStateError):
        ls.set_value((0, 0, 0, 0), 1e300)
    assert math.isfinite(ls.get_value((0, 0, 0, 0)))


def test_pool_session_strict_layer_indices_and_compute_snapshot_identity_safety() -> None:
    # Reject bool layer indices and duplicates in SessionMemoryState and MemoryStatePool
    for bad_indices in ((True,), (False,), (3, 3), (-1,), ()):
        cfg = _make_tiny_config()
        cfg.strataq.memory_layer_indices = bad_indices  # type: ignore[assignment]
        with pytest.raises(MemoryStateError):
            SessionMemoryState("s_bad", cfg)
        with pytest.raises(MemoryStateError):
            MemoryStatePool(cfg)

    # compute_snapshot_identity wraps all malformed configs & rejects bools as SnapshotError
    with pytest.raises(SnapshotError):
        compute_snapshot_identity(object())  # type: ignore[arg-type]

    bad_mutators: list[Any] = [
        lambda c: setattr(c.strataq, "num_heads", True),
        lambda c: setattr(c.strataq, "head_dim", False),
        lambda c: setattr(c.strataq, "num_memory_experts", True),
        lambda c: setattr(c.strataq, "gate_rank", "bad"),
        lambda c: setattr(c.strataq, "memory_layer_indices", (True,)),
        lambda c: setattr(c.strataq, "output_gate_softcap_limit", True),
        lambda c: setattr(c.strataq, "stable_gdn2_sqrt_erase_gate", "yes"),
        lambda c: setattr(c.backbone, "hidden_size", True),
        lambda c: setattr(c.backbone, "ple_layer_ids", (True,)),
        lambda c: setattr(c, "architectures", "BareString"),
    ]
    for mut in bad_mutators:
        cfg_bad = _make_tiny_config()
        mut(cfg_bad)
        with pytest.raises(SnapshotError):
            compute_snapshot_identity(cfg_bad)


# ---------------------------------------------------------------------------
# 10. Iteration 3 Surgical Remediation Regression Tests (BUG-8, BUG-9, BUG-11, BUG-12)
# ---------------------------------------------------------------------------


def test_pack_fp32_tensor_rejects_fp32_overflow_and_preserves_explicit_nonfinite(
    tmp_path: Path,
) -> None:
    # Finite Python floats & ints exceeding IEEE-754 FP32 range must raise SnapshotError
    for bad in (1e300, -1e300, 1e39, -3.5e38, 3.4028235677973366e38, 10**400, -(10**400), 10**39):
        with pytest.raises(SnapshotError, match="overflows FP32"):
            pack_fp32_tensor(bad)
        with pytest.raises(SnapshotError, match="overflows FP32"):
            pack_fp32_tensor([[[[bad, 0.0], [0.0, 0.0]]]])

    # Exact FP32 max and subnormal pack cleanly
    fp32_max = 3.4028234663852886e38
    shape, raw_ok = pack_fp32_tensor([fp32_max, -fp32_max, 1e-40, -0.0])
    assert shape == (4,)
    v0, v1, v2, v3 = struct.unpack("<4f", raw_ok)
    assert math.isfinite(v0) and math.isfinite(v1) and v2 > 0.0 and v3 == 0.0

    # Explicit non-finite NaN / +-Inf remain packable so check_finite=False preserves them
    _, raw_nf = pack_fp32_tensor([[[[float("nan"), float("inf")], [float("-inf"), 1.0]]]])
    nf_vals = struct.unpack("<4f", raw_nf)
    assert math.isnan(nf_vals[0])
    assert math.isinf(nf_vals[1]) and nf_vals[1] > 0.0
    assert math.isinf(nf_vals[2]) and nf_vals[2] < 0.0
    assert nf_vals[3] == 1.0

    snap_nf = tmp_path / "nonfinite.safetensors"
    save_memory_snapshot(
        snap_nf,
        {3: [[[[float("nan"), float("inf")], [float("-inf"), 1.0]]]]},
        "id_nf",
        check_finite=False,
    )
    loaded, _ = load_memory_snapshot(snap_nf, expected_identity="id_nf", check_finite=False)
    assert loaded[3][1] == raw_nf
    with pytest.raises(SnapshotError):
        load_memory_snapshot(snap_nf, expected_identity="id_nf", check_finite=True)


def test_huge_int_overflow_in_state_and_snapshot_identity() -> None:
    ls = LayerMemoryState(3, (1, 1, 2, 2))
    for huge in (10**400, -(10**400)):
        with pytest.raises(MemoryStateError, match="overflows"):
            ls.set_value((0, 0, 0, 0), huge)  # type: ignore[arg-type]
    assert ls.is_materialized is False
    assert ls.get_value((0, 0, 0, 0)) == 0.0

    cfg = _make_tiny_config()
    cfg.strataq.output_gate_softcap_limit = 10**400  # type: ignore[assignment]
    with pytest.raises(SnapshotError):
        compute_snapshot_identity(cfg)


def test_safetensors_huge_digit_int_and_duck_typed_released_memoryview(tmp_path: Path) -> None:
    # >4300-digit integer inside safetensors header must raise SnapshotError (not bare ValueError)
    huge = "1" + "0" * 5000
    hdr = (
        f'{{"memory.3":{{"dtype":"F32","shape":[1,1,2,2],"data_offsets":[0,{huge}]}}}}'
    ).encode()
    st_path = tmp_path / "huge5000.safetensors"
    st_path.write_bytes(struct.pack("<Q", len(hdr)) + hdr)
    with pytest.raises(SnapshotError, match="Invalid JSON"):
        read_safetensors_header(st_path)

    # Duck-typed state returning released memoryview or non-buffer must raise SnapshotError
    mv = memoryview(bytearray(16))
    mv.release()

    class _ReleasedState:
        shape = (1, 1, 2, 2)

        def to_fp32_bytes(self) -> memoryview:
            return mv

    class _NonBufferState:
        shape = (1, 1, 2, 2)

        def to_fp32_bytes(self) -> int:
            return 12345

    with pytest.raises(SnapshotError):
        pack_fp32_tensor(_ReleasedState())
    with pytest.raises(SnapshotError):
        pack_fp32_tensor(_NonBufferState())


def test_session_clone_after_config_mutation_and_preallocated_layers_validation() -> None:
    tiny = _make_tiny_config()
    s1 = SessionMemoryState("s1", tiny)
    s1.layer(3).set_value((0, 0, 0, 0), 2.5)
    s1.mark_committed(128)

    # Mutate config AFTER constructing s1 — clone must preserve s1's exact runtime shape & layers
    orig_shape = s1.layer_shape()
    orig_layers = s1.layer_indices()
    tiny.strataq.head_dim = 128
    tiny.strataq.memory_layer_indices = ()  # type: ignore[assignment]
    s2 = s1.clone("s2")
    assert s2.layer_shape() == orig_shape
    assert s2.layer_indices() == orig_layers
    for idx in orig_layers:
        assert s2.layer(idx).shape == orig_shape
    assert s2.layer(3).get_value((0, 0, 0, 0)) == pytest.approx(2.5)

    # Unconditional backend validation & defensive _preallocated_layers invariants
    valid_layers = {3: LayerMemoryState(3, (1, 2, 4, 4))}
    with pytest.raises(MemoryStateError, match="Unsupported memory state backend"):
        SessionMemoryState(
            "bad_be", tiny, backend="bogus", _preallocated_layers=valid_layers  # type: ignore[arg-type]
        )
    with pytest.raises(MemoryStateError, match="non-empty mapping"):
        SessionMemoryState("empty", tiny, _preallocated_layers={})
    with pytest.raises(MemoryStateError, match="non-negative ints"):
        SessionMemoryState(
            "bool_k",
            tiny,
            _preallocated_layers={True: LayerMemoryState(1, (1, 2, 4, 4))},  # type: ignore[dict-item]
        )
    with pytest.raises(MemoryStateError, match="LayerMemoryState"):
        SessionMemoryState(
            "bad_val", tiny, _preallocated_layers={3: "not_a_layer"}  # type: ignore[dict-item]
        )
    with pytest.raises(MemoryStateError, match="layer_idx"):
        SessionMemoryState(
            "mismatch_idx", tiny, _preallocated_layers={3: LayerMemoryState(7, (1, 2, 4, 4))}
        )
    with pytest.raises(MemoryStateError, match="uniform shape"):
        SessionMemoryState(
            "mismatch_shape",
            tiny,
            _preallocated_layers={
                3: LayerMemoryState(3, (1, 2, 4, 4)),
                7: LayerMemoryState(7, (1, 2, 8, 8)),
            },
        )


