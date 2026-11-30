"""Candidate budgets, separate from production admission and reserves."""
from dataclasses import dataclass
from pathlib import PureWindowsPath


@dataclass(frozen=True)
class Candidate:
    actual_peak_bytes: int = 2952790016
    ws_target_bytes: int = 2684354560
    private_commit_limit_bytes: int = 2952790016
    external_available_reserve_bytes: int = 1073741824
    cpu_available_bytes: int = 4026531840
    readiness_bytes: int = 4160749568
    total_seconds: int = 1200
    wait_seconds: int = 600
    logical_io_bytes: int = 12884901888
    artifact_bytes: int = 2147483648
    disk_free_bytes: int = 8589934592
    gpu_reserved_peak_bytes: int = 5905580032
    gpu_free_bytes: int = 1073741824


CANDIDATE = Candidate()
BASE_COMMIT = "50c2956a1b45551b22d9636ce5714cb6ad0944ff"
BASE_TREE = "30e8edbddb6da004820928bc33d1927c966e38b7"
MODEL = {"cnn_out_channels": 128, "cnn_kernel_sizes": [1, 3, 5, 7, 10],
         "d_model": 256, "nhead": 8, "num_encoder_layers": 4, "dropout_rate": 0.3}


def need(value, message):
    if not value:
        raise RuntimeError(message)


def require_profile_spec(spec):
    expected = {"train_start": "2020-10-01", "train_end": "2021-03-31",
        "source": "Z:/dev/train_data_t1_v2/train_data_v1_F60-0f3a9834_20130101-20260930_990e3d03e1f9.parquet",
        "val_start": "2021-04-01", "val_end": "2021-09-30", "batch_size": 1024,
        "epochs": 12, "seed": 42, "learning_rate": 0.0012, "build_only": True,
        "device": "cuda:0", "context_membership": "past_only_v1",
        "cublas_workspace_config": ":4096:8"}
    for key, value in expected.items():
        actual = getattr(spec, key)
        if key == "source":
            need(type(actual) is str and PureWindowsPath(actual) == PureWindowsPath(str(value)),
                 "profile spec: source")
        else:
            need(type(actual) is type(value) and actual == value, "profile spec: " + key)
    need(dict(spec.model) == {**MODEL, "cnn_kernel_sizes": tuple(MODEL["cnn_kernel_sizes"])},
         "profile model differs")
    b = spec.budget
    for key, value in {"max_peak_bytes": CANDIDATE.actual_peak_bytes,
            "max_logical_io_bytes": CANDIDATE.logical_io_bytes,
            "max_artifact_bytes": CANDIDATE.artifact_bytes, "max_seconds": 1200,
            "narrow_io_bytes": 12884901888, "wide_io_bytes": 12884901888, "metadata_io_bytes": 12884901888,
            "training_reserve_bytes": 1073741824, "checkpoint_reserve_bytes": 49283072,
            "gpu_max_reserved_peak_bytes": 5905580032, "gpu_min_free_bytes": 1073741824}.items():
        need(type(getattr(b, key)) is int and getattr(b, key) == value, "profile budget: " + key)


def refuse_real_run():
    raise RuntimeError("DRAFT_NOT_AUTHORIZED: layered setup observation needs frozen QG "
                       "and a separate real profile GO; no heavy launch entry is enabled")
