"""Independent NumPy-only decoder on held file descriptors, never data imports."""
from __future__ import annotations

import ast
import hashlib
import json
import mmap
from contextlib import ExitStack, contextmanager

import numpy as np

from .windows_read_lock import LockedRead


def canonical(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
                                     ensure_ascii=True).encode()).hexdigest()


@contextmanager
def map_npy(held, expected_dtype):
    stream = held.file
    stream.seek(0)
    magic = stream.read(8)
    if magic not in (b"\x93NUMPY\x01\x00", b"\x93NUMPY\x02\x00"):
        raise ValueError("BLOCKED_INPUT: NPY magic/version")
    size = 2 if magic[-2] == 1 else 4
    length_bytes = stream.read(size)
    if len(length_bytes) != size:
        raise ValueError("BLOCKED_INPUT: truncated NPY length")
    length = int.from_bytes(length_bytes, "little")
    if not 1 <= length <= 65536:
        raise ValueError("BLOCKED_INPUT: NPY header bound")
    data = stream.read(length)
    if len(data) != length or not data.endswith(b"\n"):
        raise ValueError("BLOCKED_INPUT: truncated NPY header")
    parsed = ast.parse(data.decode("latin1").strip(), mode="eval").body
    if not isinstance(parsed, ast.Dict) or len(parsed.keys) != 3:
        raise ValueError("BLOCKED_INPUT: NPY header must have three unique keys")
    header = ast.literal_eval(parsed)
    if not isinstance(header, dict) or set(header) != {"descr", "shape", "fortran_order"}:
        raise ValueError("BLOCKED_INPUT: NPY header keys")
    dtype, shape = np.dtype(header["descr"]), header["shape"]
    if (dtype.hasobject or dtype.fields or dtype != np.dtype(expected_dtype)
            or dtype.byteorder == ">" or not isinstance(shape, tuple) or len(shape) != 1
            or type(shape[0]) is not int or shape[0] < 0 or header["fortran_order"] is not False):
        raise ValueError("BLOCKED_INPUT: NPY dtype/shape/order")
    offset = stream.tell()
    if offset % 16 or shape[0] > (2**63 - 1 - offset) // dtype.itemsize:
        raise ValueError("BLOCKED_INPUT: NPY offset/overflow")
    if offset + shape[0] * dtype.itemsize != held.before["size"]:
        raise ValueError("BLOCKED_INPUT: NPY file length")
    held.verify()
    mapping = mmap.mmap(stream.fileno(), 0, access=mmap.ACCESS_READ)
    try:
        array = np.ndarray(shape, dtype=dtype, buffer=mapping, offset=offset)
        array.flags.writeable = False
        yield array
        held.verify()
    finally:
        mapping.close()


def literals(path, *, budget=None, stack=None):
    values = {}
    if budget is not None:
        if stack is None:
            raise ValueError("BLOCKED_INPUT: literal read requires held ExitStack")
        held = stack.enter_context(LockedRead(path))
        budget.charge(held.before["size"], "source_metadata")
        if held.before["size"] > 256 * 1024:
            raise ValueError("BLOCKED_INPUT: source literal size")
        text = held.file.read().decode("utf-8")
    else:
        text = path.read_text(encoding="utf-8")
    for node in ast.parse(text).body:
        target = node.target if isinstance(node, ast.AnnAssign) else (
            node.targets[0] if isinstance(node, ast.Assign) and len(node.targets) == 1 else None)
        if isinstance(target, ast.Name) and isinstance(node, (ast.Assign, ast.AnnAssign)) and node.value is not None:
            try:
                values[target.id] = ast.literal_eval(node.value)
            except (ValueError, TypeError):
                pass
    return values


def key_payload(cfg, role, span, identity, schema_text, schema_constants, scaler_constants):
    """Restricted F1 relative identity reconstruction, only for actual cache location."""
    if (cfg["NORMALIZE"], cfg["SEQ_LEN"], cfg["HORIZON"], cfg["LABEL_MODE"],
            cfg["MAX_WINDOWS_PER_CODE"], cfg["MAX_CODES"]) != ("relative", 60, 10, "excess", 250, None):
        raise ValueError("BLOCKED_INPUT: unsupported cache configuration")
    if (scaler_constants["P_CLIP"], scaler_constants["ASINH_CLIP"], scaler_constants["N_CLIP"],
            scaler_constants["AMIHUD_SCALE"], scaler_constants["RELATIVE_TRANSFORM_VERSION"],
            scaler_constants["SCALER_VERSION"]) != ((-5., 5.), 5., (0., 1.), 1e12,
                                                   "relative_transform_v1", "v4_per_code"):
        raise ValueError("BLOCKED_INPUT: unsupported transform literal snapshot")
    groups, rules = schema_constants["FEATURE_GROUPS"], {}
    for group, columns in groups.items():
        for column in columns:
            clip = {"P": [-5., 5.], "R": [-5., 5.], "N": [0., 1.]}.get(group)
            if group == "G":
                clip = scaler_constants["G9_RAW_CLIP"][column]
            rules[column] = {"group": group, "transform": {"P": "relative", "R": "asinh",
                             "N": "clip01", "G": "fixed_clip"}[group], "clip": clip,
                             "robust": group == "P", "winsor": None,
                             "scale": 1e12 if column == "amihud" else 1.,
                             "relative_denominator": "close" if group == "P" else None}
    features = cfg["preprocessing"]["feature_cols"]
    if features != [column for columns in groups.values() for column in columns]:
        raise ValueError("BLOCKED_INPUT: nondefault feature configuration")
    transform = canonical({"rules": rules, "version": "relative_transform_v1",
                           "mask_columns": ["g9_observed_mask"]})
    base = {"parquet_path": identity["path"], "size": identity["size"], "mtime_ns": identity["mtime_ns"],
            "row_count": identity["row_count"], "schema_fingerprint": hashlib.sha256(schema_text.encode()).hexdigest(),
            "fit_start_date": span[0], "fit_end_date": span[1], "feature_cols": features,
            "normalize": "relative", "per_code_add_mask": True, "filter_is_trading": True,
            "max_codes": None, "transform_digest": transform, "scaler_version": "v4_per_code"}
    payload = {"cache_format_version": "v3_relative_groups", "base_identity": base, "role": role,
               "rolling_scope": None, "scaler_identity_hash": transform, "seq_len": 60, "horizon": 10,
               "max_windows_per_code": 250, "bins_digest": canonical([float(x) for x in cfg["BINS"]])[:16],
               "label_mode": "excess"}
    if not cfg["CS_RANK"] or not cfg["MKT_FACTORS"]:
        raise ValueError("BLOCKED_INPUT: default cross-section configuration required")
    payload.update(cs_rank=True, cs_rank_features=cfg["preprocessing"]["cs_rank_features"],
                   mkt_factors=True, mkt_factor_list=cfg["preprocessing"]["mkt_factor_list"])
    return payload


@contextmanager
def cache_arrays(root, key, budget):
    matches = sorted(root.glob(key + "-g*"))
    if len(matches) != 1:
        raise ValueError("BLOCKED_INPUT: cache generation missing/ambiguous")
    with ExitStack() as stack:
        held = {name: stack.enter_context(LockedRead(matches[0] / name)) for name in (
            "meta.json", ".ok", "kline_time.npy", "open.npy", "window_starts.npy", "window_code_ids.npy")}
        for name, lock in held.items():
            budget.charge(lock.before["size"], "cache_conservative" if name.endswith(".npy") else "metadata")
        if held[".ok"].before["size"] != 0 or held["meta.json"].before["size"] > 1024**2:
            raise ValueError("BLOCKED_INPUT: cache metadata bound")
        meta = json.load(held["meta.json"].file)
        if meta["cache_key"] != key or meta["cache_format_version"] != "v3_relative_groups":
            raise ValueError("BLOCKED_INPUT: cache key/version")
        arrays = {name: stack.enter_context(map_npy(held[name + ".npy"], dtype)) for name, dtype in (
            ("kline_time", "int64"), ("open", "float64"), ("window_starts", "int32"), ("window_code_ids", "int32"))}
        identities = {name: {"before": lock.before} for name, lock in held.items()}
        yield meta, arrays, identities
        for name, lock in held.items():
            lock.verify()
            identities[name]["after"] = lock.identity()


def decode_actual(meta, arrays, codes, start, check=None):
    """Decode actual cache rows/indices only; never decides the oracle's sample."""
    if check is not None:
        check()
    names, offsets, counts = meta["codes"], meta["offsets"], meta["n_per_code"]
    if (len(set(names)) != len(names) or len(names) != len(offsets) or len(names) != len(counts)
            or any(type(x) is not int or x < 0 for x in offsets + counts)):
        raise ValueError("BLOCKED_INPUT: cache group metadata")
    cursor = 0
    for offset, count in zip(offsets, counts):
        if offset != cursor:
            raise ValueError("BLOCKED_INPUT: overlapping/noncontiguous groups")
        cursor += count
    if cursor != meta["total_rows"] or any(len(arrays[n]) != cursor for n in ("open", "kline_time")):
        raise ValueError("BLOCKED_INPUT: cache rows shape")
    starts, ids = arrays["window_starts"], arrays["window_code_ids"]
    if len(starts) != len(ids) or len(starts) != meta["n_windows"]:
        raise ValueError("BLOCKED_INPUT: cache window shape")
    if np.any(ids < 0) or np.any(ids >= len(names)) or np.any(starts < 0):
        raise ValueError("BLOCKED_INPUT: cache index bound")
    wanted, output_rows, output_windows, absent = set(codes), [], [], []
    for code in sorted(wanted):
        if check is not None:
            check()
        if code not in names:
            absent.append(code)
            continue
        code_id = names.index(code)
        offset, count = offsets[code_id], counts[code_id]
        times = arrays["kline_time"][offset:offset + count]
        if np.any(times[1:] <= times[:-1]):
            raise ValueError("BLOCKED_INPUT: duplicate/reverse cache time")
        dates = [str(np.datetime64(int(t), "ns")) for t in times]
        if any(not date.endswith("T00:00:00.000000000") for date in dates):
            raise ValueError("BLOCKED_INPUT: nonmidnight cache time")
        dates = [date[:10] for date in dates]
        output_rows.extend({"code": code, "time": date, "context": date < start,
                            "open": float(arrays["open"][offset + i])} for i, date in enumerate(dates))
        positions = np.flatnonzero(ids == code_id)
        seen = set()
        for position in positions:
            if check is not None:
                check()
            s = int(starts[position])
            if s in seen or s + 70 >= count:
                raise ValueError("BLOCKED_INPUT: duplicate/window dependency bound")
            seen.add(s)
            output_windows.append({"code": code, "label": dates[s + 59], "inputs": dates[s:s + 60],
                                   "prices": [dates[s + 60], dates[s + 70]]})
    # Validate every actual index, not only selected codes.
    for begin in range(0, len(ids), 32768):
        if check is not None:
            check()
        chunk_ids = ids[begin:begin + 32768]
        chunk_starts = starts[begin:begin + 32768]
        if np.any(chunk_starts.astype(np.int64) + 60 > np.asarray(counts)[chunk_ids]):
            raise ValueError("BLOCKED_INPUT: unselected cache index bound")
    if check is not None:
        check()
    return {"rows": output_rows, "windows": output_windows, "absent_codes": absent}
