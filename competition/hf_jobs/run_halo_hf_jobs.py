"""Halo V3 on Hugging Face Jobs: overlay/data upload, Halo-DiLoCo training, sampling, UnblockSim and general evals.

Everything runs on HF Jobs with Halo's public images; the laptop needs no GPU and no container runtime. The
launcher talks to the Hub through the ``huggingface_hub`` SDK (>= 1.8.0: ``run_job`` + ``Volume``) when it is
importable, else through the ``hf`` CLI (``uv tool install "huggingface_hub>=1.8.0"``). Either way::

    uv run --with "huggingface_hub>=1.8.0" python competition/hf_jobs/run_halo_hf_jobs.py <command> --dry-run ...
    python3 competition/hf_jobs/run_halo_hf_jobs.py <command> --dry-run ...            # CLI backend / plan only

Commands (every launch prints its spec and a cost estimate first; ``--dry-run`` stops there):

* ``upload-overlay``  pack tracked Halo sources (``halo``, ``scripts``, ``examples``, ``unblocksim/unblocksim``,
  ``competition/hf_jobs``; never ``.env``/data/secrets) into ``overlay/<tag>.tar.gz`` in the bucket.
* ``upload-data``     upload a dataset directory to ``data/<name>/`` in the bucket.
* ``train``           Halo-DiLoCo on ``h200x4`` (one worker per GPU) with the overlay at ``/opt/halo-src``; saves
  ``final_adapter`` and optionally a merged BF16 checkpoint under ``/outputs/runs/<run>/``.
* ``sample``          1x H200: base greedy completions for replay prompts and/or K sampled UnblockSim completions
  per policy (base / adapters) for White Circle reward augmentation.
* ``eval``            1x H200: ``scripts/competition/eval_unblocksim.py`` over several adapters (greedy + sampled
  repeats) into ``/outputs/evals/<run>/``.
* ``general-eval``    1x H200: ``scripts/competition/eval_general.py`` base vs fine-tuned (HF+PEFT or vLLM image).
* ``status`` / ``logs`` / ``wait``  inspect submitted jobs.

The token comes from ``HF_TOKEN`` or ``~/.cache/huggingface/token`` and is never printed or written anywhere.
"""

# ruff: noqa: T201 -- a CLI: printed plans, cost estimates and job ids are its interface.
from __future__ import annotations

import argparse
import base64
import contextlib
import fnmatch
import hashlib
import io
import json
import math
import os
import re
import shlex
import shutil
import signal
import subprocess
import sys
import tarfile
import tempfile
import time
from pathlib import Path
from typing import Any

THIS_FILE = Path(__file__).resolve()
REPO_ROOT = THIS_FILE.parents[2]
DEFAULT_BUCKET = "farceexowatt/halo-runs"
MOUNT = "/outputs"
OVERLAY_ROOT = "/opt/halo-src"
HALO_VERSION = "1.3.0"
HOPPER_IMAGE = f"public.ecr.aws/whitecircle/halo:hopper-{HALO_VERSION}"
VLLM_IMAGE = f"public.ecr.aws/whitecircle/halo:vllm-0.32.0-{HALO_VERSION}"
DEFAULT_MODEL = "mistralai/Ministral-3-8B-Instruct-2512-BF16"
DEFAULT_TRAIN_CONFIG = "examples/grpo/offline/ministral3/ministral3-8b-unblocksim-v3-diloco.yaml"
OFFLINE_SCRIPT = "scripts/training/grpo/offline.py"
DILOCO_AGGREGATIONS = ("nesterov_mean", "eval_weighted", "ties_nesterov", "lora_stack_svd")
DILOCO_AGGREGATION_ALIASES = {"mean": "nesterov_mean", "ties": "ties_nesterov"}
DILOCO_AGGREGATION_CHOICES = (*DILOCO_AGGREGATIONS, *DILOCO_AGGREGATION_ALIASES)
OVERLAY_PATHS = ("halo", "scripts", "examples", "unblocksim/unblocksim", "competition/hf_jobs")
OVERLAY_EXCLUDE_GLOBS = (
    ".env",
    ".env.*",
    "*.env",
    "*.pem",
    "*.key",
    "*.p12",
    "*.pfx",
    "id_rsa*",
    "id_ed25519*",
    "*secret*",
    "credentials*.json",
    ".netrc",
    "*.jsonl",
    "*.parquet",
    "*.arrow",
    "*.safetensors",
    "*.pt",
    "*.bin",
    "*.npz",
    "*.mp4",
    "*.pyc",
)
OVERLAY_MAX_FILE_BYTES = 5_000_000
DATA_DEFAULT_GLOBS = ("*.jsonl", "*.json")
# USD per hour; refreshed from the Hub when the SDK is available (`hf jobs hardware`, 2026-12-03).
FLAVOR_USD_PER_HOUR = {
    "cpu-basic": 0.01,
    "cpu-upgrade": 0.03,
    "a100-large": 2.50,
    "a100x4": 10.00,
    "a100x8": 20.00,
    "h200": 5.00,
    "h200x2": 10.00,
    "h200x4": 20.00,
    "h200x8": 40.00,
    "rtx-pro-6000": 2.75,
    "rtx-pro-6000x2": 5.50,
    "rtx-pro-6000x4": 11.00,
    "rtx-pro-6000x8": 22.00,
}
FLAVOR_GPUS = {"h200": 1, "h200x2": 2, "h200x4": 4, "h200x8": 8, "a100-large": 1, "a100x4": 4, "a100x8": 8}
NAME_PATTERN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,95}$")


class LauncherError(RuntimeError):
    """A user-facing launcher failure."""


# ---------------------------------------------------------------------------------------------------------------------
# Small helpers (Python 3.9-safe at runtime: the laptop's system python3 runs --help and --dry-run)
# ---------------------------------------------------------------------------------------------------------------------
def _check_name(kind: str, value: str) -> str:
    if not NAME_PATTERN.match(value or ""):
        raise LauncherError(f"{kind} {value!r} must be 1-96 chars of letters, digits, '.', '-' or '_'.")
    return value


def parse_duration(value: str) -> int:
    """'90m', '3h', '2h30m', '1d', '5400' or '5400s' -> seconds."""
    text = str(value).strip().lower()
    if not re.fullmatch(r"\d+(?:\.\d+)?[smhd]?|(?:\d+(?:\.\d+)?[smhd])+", text):
        raise LauncherError(f"Invalid duration {value!r}; use e.g. 45m, 3h, 2h30m or 5400.")
    scale = {"": 1, "s": 1, "m": 60, "h": 3600, "d": 86400}
    seconds = int(sum(float(number) * scale[unit] for number, unit in re.findall(r"(\d+(?:\.\d+)?)([smhd]?)", text)))
    if seconds < 60:
        raise LauncherError("Timeouts below 60 seconds are not useful for GPU jobs.")
    return seconds


def _utc_stamp() -> str:
    return time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())


def read_token() -> str | None:
    """HF_TOKEN, then the HF CLI's stored token; the value is never printed."""
    token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
    if token and token.strip():
        return token.strip()
    candidates = []
    if os.environ.get("HF_TOKEN_PATH"):
        candidates.append(Path(os.environ["HF_TOKEN_PATH"]))
    if os.environ.get("HF_HOME"):
        candidates.append(Path(os.environ["HF_HOME"]) / "token")
    candidates.append(Path.home() / ".cache" / "huggingface" / "token")
    for path in candidates:
        with contextlib.suppress(OSError):
            text = path.expanduser().read_text(encoding="utf-8").strip()
            if text:
                return text
    return None


def _redact(text: str, token: str | None) -> str:
    return text.replace(token, "***") if token else text


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _git(*args: str) -> str | None:
    try:
        result = subprocess.run(
            ["git", "-C", str(REPO_ROOT), *args], capture_output=True, text=True, timeout=30, check=False
        )
    except (OSError, subprocess.SubprocessError):
        return None
    return result.stdout if result.returncode == 0 else None


def _b64_json(value: Any) -> str:
    return base64.b64encode(json.dumps(value, sort_keys=True).encode("utf-8")).decode("ascii")


def _from_b64_json(value: str) -> Any:
    return json.loads(base64.b64decode(value.encode("ascii")).decode("utf-8"))


def _print_json(label: str, value: Any) -> None:
    print(f"{label}:\n{json.dumps(value, indent=2, sort_keys=True)}", flush=True)


# ---------------------------------------------------------------------------------------------------------------------
# Hub backends: huggingface_hub SDK (preferred) or the `hf` CLI
# ---------------------------------------------------------------------------------------------------------------------
def _sdk_module() -> Any | None:
    try:
        import huggingface_hub  # noqa: PLC0415 -- optional: the CLI backend and --dry-run work without it.
    except ImportError:
        return None
    version = tuple(int(part) for part in re.findall(r"\d+", huggingface_hub.__version__)[:2])
    if version < (1, 8) or not hasattr(huggingface_hub, "run_job") or not hasattr(huggingface_hub, "Volume"):
        return None
    return huggingface_hub


class Hub:
    """Uploads, job submission and job inspection through the SDK or the `hf` CLI."""

    def __init__(self, backend: str, *, dry_run: bool):
        self.dry_run = dry_run
        self.token = read_token()
        sdk = _sdk_module() if backend in {"auto", "sdk"} else None
        cli = shutil.which("hf") if backend in {"auto", "cli"} else None
        if backend == "sdk" and sdk is None:
            raise LauncherError(
                '--hub-backend sdk needs huggingface_hub>=1.8.0: uv run --with "huggingface_hub>=1.8.0" ...'
            )
        if backend == "cli" and cli is None:
            raise LauncherError('--hub-backend cli needs the hf CLI: uv tool install "huggingface_hub>=1.8.0"')
        self.sdk = sdk
        self.cli = cli
        self.kind = "sdk" if sdk is not None else ("cli" if cli is not None else "none")
        if self.kind == "none" and not dry_run:
            raise LauncherError(
                'Neither huggingface_hub>=1.8.0 nor the hf CLI is available. Run with uv run --with "huggingface_hub>=1.8.0" '
                'or uv tool install "huggingface_hub>=1.8.0".'
            )
        if not self.token and not dry_run:
            raise LauncherError("No Hugging Face token: export HF_TOKEN or run `hf auth login`.")

    # -- pricing -------------------------------------------------------------------------------------------------------
    def hourly_rate(self, flavor: str) -> tuple[float | None, str]:
        if self.sdk is not None and self.token:
            with contextlib.suppress(Exception):
                for info in self.sdk.HfApi(token=self.token).list_jobs_hardware():
                    if getattr(info, "name", None) == flavor and getattr(info, "unit_cost_usd", None) is not None:
                        unit = str(getattr(info, "unit_label", "minute"))
                        per_unit = float(info.unit_cost_usd)
                        return (per_unit * 60.0 if unit.startswith("min") else per_unit), "hub"
        rate = FLAVOR_USD_PER_HOUR.get(flavor)
        return rate, "table"

    # -- CLI plumbing --------------------------------------------------------------------------------------------------
    def _run_cli(self, arguments: list[str], *, capture: bool = True) -> str:
        assert self.cli is not None
        environment = dict(os.environ)
        if self.token:
            environment["HF_TOKEN"] = self.token
        result = subprocess.run(
            [self.cli, *arguments], capture_output=capture, text=True, env=environment, check=False
        )
        output = (result.stdout or "") + (result.stderr or "")
        if result.returncode != 0:
            raise LauncherError(
                f"hf {' '.join(arguments[:3])} failed ({result.returncode}): {_redact(output, self.token)[-2000:]}"
            )
        return _redact(output, self.token)

    # -- buckets -------------------------------------------------------------------------------------------------------
    def ensure_bucket(self, bucket: str) -> None:
        if self.dry_run:
            return
        if self.sdk is not None:
            self.sdk.HfApi(token=self.token).create_bucket(bucket, private=True, exist_ok=True)
            return
        with contextlib.suppress(LauncherError):
            self._run_cli(["buckets", "info", bucket])
            return
        self._run_cli(["buckets", "create", bucket, "--private"])

    def upload_files(self, bucket: str, files: list[tuple[Path, str]]) -> None:
        """Upload ``(local_path, path_in_bucket)`` pairs."""
        if self.dry_run:
            return
        if self.sdk is not None:
            api = self.sdk.HfApi(token=self.token)
            batch: list[tuple[str, str]] = []
            for local, remote in files:
                batch.append((str(local), remote))
                if len(batch) == 50:
                    api.batch_bucket_files(bucket, add=batch)
                    batch = []
            if batch:
                api.batch_bucket_files(bucket, add=batch)
            return
        for local, remote in files:
            self._run_cli(["buckets", "cp", str(local), f"hf://buckets/{bucket}/{remote}"])

    def bucket_listing(self, bucket: str, prefix: str) -> list[str] | None:
        """Paths under a bucket prefix, or None when they cannot be listed (dry runs, CLI backend)."""
        if self.dry_run or self.sdk is None:
            return None
        with contextlib.suppress(Exception):
            api = self.sdk.HfApi(token=self.token)
            return [
                str(getattr(item, "path", item))
                for item in api.list_bucket_tree(bucket, prefix=prefix, recursive=True)
            ]
        return None

    # -- jobs ----------------------------------------------------------------------------------------------------------
    def run_job(self, spec: dict[str, Any]) -> str:
        if self.sdk is not None:
            volume = self.sdk.Volume(type="bucket", source=spec["bucket"], mount_path=MOUNT)
            job = self.sdk.run_job(
                image=spec["image"],
                command=spec["command"],
                env=spec["env"],
                secrets=spec.get("secrets") or None,
                flavor=spec["flavor"],
                timeout=spec["timeout_seconds"],
                name=spec["name"],
                labels=spec["labels"],
                volumes=[volume],
                token=self.token,
            )
            url = getattr(job, "url", "")
            print(f"Submitted HF Job {job.id} {url}", flush=True)
            return str(job.id)
        output = self._run_cli(self.cli_run_arguments(spec, detach=True))
        match = re.findall(r"\b([0-9a-f]{20,40})\b", output)
        if not match:
            raise LauncherError(f"Could not read the job id from the hf CLI output: {output[-500:]}")
        print(output.strip(), flush=True)
        return match[-1]

    @staticmethod
    def cli_run_arguments(spec: dict[str, Any], *, detach: bool) -> list[str]:
        arguments = ["jobs", "run", "--detach" if detach else "--dry-run"]
        arguments += ["--name", spec["name"], "--flavor", spec["flavor"], "--timeout", f"{spec['timeout_seconds']}s"]
        for key, value in sorted(spec["labels"].items()):
            arguments += ["--label", f"{key}={value}"]
        for key, value in sorted(spec["env"].items()):
            arguments += ["-e", f"{key}={value}"]
        for key in sorted(spec.get("secrets") or {}):
            arguments += ["--secrets", key]
        arguments += ["-v", f"hf://buckets/{spec['bucket']}:{MOUNT}", spec["image"], "--", *spec["command"]]
        return arguments

    def cli_dry_run(self, spec: dict[str, Any]) -> str:
        if self.cli is None:
            raise LauncherError("--cli-dry-run needs the hf CLI on PATH.")
        return self._run_cli(self.cli_run_arguments(spec, detach=False))

    def inspect(self, job_id: str) -> dict[str, Any]:
        if self.sdk is not None:
            info = self.sdk.HfApi(token=self.token).inspect_job(job_id=job_id)
            status = getattr(info, "status", None)
            return {
                "id": info.id,
                "status": getattr(status, "stage", str(status)),
                "message": getattr(status, "message", None),
                "flavor": getattr(info, "flavor", None),
                "url": getattr(info, "url", None),
                "created_at": str(getattr(info, "created_at", "")),
                "finished_at": str(getattr(info, "finished_at", "")),
            }
        return {"raw": self._run_cli(["jobs", "inspect", job_id])}

    def logs(self, job_id: str, *, follow: bool, tail: int | None) -> None:
        if self.sdk is not None:
            api = self.sdk.HfApi(token=self.token)
            for line in api.fetch_job_logs(job_id=job_id, follow=follow, tail=tail):
                print(_redact(str(line).rstrip("\n"), self.token), flush=True)
            return
        arguments = (
            ["jobs", "logs", job_id] + (["--follow"] if follow else []) + (["--tail", str(tail)] if tail else [])
        )
        print(self._run_cli(arguments), flush=True)

    def wait(self, job_id: str, timeout_seconds: int | None) -> dict[str, Any]:
        if self.sdk is not None:
            self.sdk.HfApi(token=self.token).wait_for_job(job_id, timeout=timeout_seconds, poll_interval=30.0)
            return self.inspect(job_id)
        arguments = ["jobs", "wait", job_id] + (["--timeout", f"{timeout_seconds}s"] if timeout_seconds else [])
        with contextlib.suppress(LauncherError):
            self._run_cli(arguments)
        return self.inspect(job_id)


# ---------------------------------------------------------------------------------------------------------------------
# upload-overlay / upload-data
# ---------------------------------------------------------------------------------------------------------------------
def _excluded(path: str) -> str | None:
    name = path.rsplit("/", 1)[-1]
    parts = path.split("/")
    if "__pycache__" in parts or ".git" in parts:
        return "cache"
    for pattern in OVERLAY_EXCLUDE_GLOBS:
        if fnmatch.fnmatch(name.lower(), pattern):
            return pattern
    return None


def _overlay_members(
    from_head: bool, extra_paths: list[str]
) -> tuple[list[tuple[str, bytes, int]], list[dict[str, str]]]:
    """(path, content, mode) members of the overlay and the files that were left out with the reason."""
    paths = list(OVERLAY_PATHS) + list(extra_paths)
    members: list[tuple[str, bytes, int]] = []
    skipped: list[dict[str, str]] = []
    if from_head:
        archive = subprocess.run(
            ["git", "-C", str(REPO_ROOT), "archive", "--format=tar", "HEAD", "--", *paths],
            capture_output=True,
            check=False,
        )
        if archive.returncode != 0:
            raise LauncherError(f"git archive failed: {archive.stderr.decode(errors='replace')[-500:]}")
        with tarfile.open(fileobj=io.BytesIO(archive.stdout), mode="r:") as source:
            for info in source.getmembers():
                if not info.isfile():
                    continue
                reason = _excluded(info.name) or ("size" if info.size > OVERLAY_MAX_FILE_BYTES else None)
                if reason:
                    skipped.append({"path": info.name, "reason": reason})
                    continue
                handle = source.extractfile(info)
                assert handle is not None
                members.append((info.name, handle.read(), 0o755 if info.mode & 0o111 else 0o644))
    else:
        listing = _git("ls-files", "-z", "--cached", "--others", "--exclude-standard", "--", *paths)
        if listing is None:
            raise LauncherError("git ls-files failed; run from a git checkout or pass --from-head.")
        for relative in sorted(set(filter(None, listing.split("\0")))):
            local = REPO_ROOT / relative
            if not local.is_file():
                continue  # deleted in the worktree
            size = local.stat().st_size
            reason = _excluded(relative) or ("size" if size > OVERLAY_MAX_FILE_BYTES else None)
            if reason:
                skipped.append({"path": relative, "reason": reason})
                continue
            members.append((relative, local.read_bytes(), 0o755 if os.access(local, os.X_OK) else 0o644))
    members.sort(key=lambda member: member[0])
    if not any(path == "halo/__init__.py" for path, _, _ in members):
        raise LauncherError(
            "The overlay has no halo/__init__.py; refusing to upload an overlay that cannot import halo."
        )
    return members, skipped


def build_overlay(tag: str, *, from_head: bool, extra_paths: list[str], destination: Path) -> dict[str, Any]:
    members, skipped = _overlay_members(from_head, extra_paths)
    head = (_git("rev-parse", "HEAD") or "").strip() or None
    dirty_listing = _git("status", "--porcelain", "--", *OVERLAY_PATHS, *extra_paths)
    tree = hashlib.sha256()
    for path, content, _ in members:
        tree.update(path.encode() + b"\0" + _sha256_bytes(content).encode() + b"\n")
    manifest = {
        "tag": tag,
        "git_sha": head,
        "source": "git archive HEAD" if from_head else "worktree (tracked + untracked, .gitignore respected)",
        "dirty": bool(dirty_listing.strip()) if (dirty_listing is not None and not from_head) else False,
        "paths": list(OVERLAY_PATHS) + list(extra_paths),
        "file_count": len(members),
        "tree_sha256": tree.hexdigest(),
        "skipped": skipped,
        "created_utc": _utc_stamp(),
    }
    manifest_bytes = (json.dumps(manifest, indent=2, sort_keys=True) + "\n").encode("utf-8")
    with tarfile.open(destination, mode="w:gz", format=tarfile.PAX_FORMAT) as target:
        for path, content, mode in [*members, ("OVERLAY_MANIFEST.json", manifest_bytes, 0o644)]:
            info = tarfile.TarInfo(path)
            info.size = len(content)
            info.mode = mode
            info.mtime = 0
            info.uid = info.gid = 0
            info.uname = info.gname = "root"
            target.addfile(info, io.BytesIO(content))
    manifest["archive_bytes"] = destination.stat().st_size
    manifest["archive_sha256"] = _sha256_bytes(destination.read_bytes())
    return manifest


def cmd_upload_overlay(args: argparse.Namespace, hub: Hub) -> int:
    head = ((_git("rev-parse", "--short=10", "HEAD") or "nogit").strip()) or "nogit"
    tag = _check_name("overlay tag", args.tag or f"{head}-{_utc_stamp()}")
    with tempfile.TemporaryDirectory(prefix="halo-overlay-") as temporary:
        archive = Path(temporary) / f"{tag}.tar.gz"
        manifest = build_overlay(tag, from_head=args.from_head, extra_paths=args.extra_path or [], destination=archive)
        manifest_path = Path(temporary) / f"{tag}.manifest.json"
        manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        remote = f"overlay/{tag}.tar.gz"
        summary = {
            "bucket_uri": f"hf://buckets/{args.bucket}/{remote}",
            "container_path": f"{MOUNT}/{remote}",
            "tag": tag,
            "files": manifest["file_count"],
            "skipped": len(manifest["skipped"]),
            "archive_mb": round(manifest["archive_bytes"] / 1e6, 2),
            "archive_sha256": manifest["archive_sha256"],
            "git_sha": manifest["git_sha"],
            "dirty": manifest["dirty"],
            "source": manifest["source"],
            "backend": hub.kind,
        }
        _print_json("Overlay", summary)
        if args.list_files:
            with tarfile.open(archive, "r:gz") as source:
                print("\n".join(source.getnames()))
        if args.dry_run:
            print("Dry run: nothing uploaded. Cost: $0 (bucket storage only).")
            return 0
        hub.ensure_bucket(args.bucket)
        hub.upload_files(args.bucket, [(archive, remote), (manifest_path, f"overlay/{tag}.manifest.json")])
    print(f"Uploaded overlay {tag}. Use --overlay-tag {tag} for train/sample/eval/general-eval.")
    return 0


def cmd_upload_data(args: argparse.Namespace, hub: Hub) -> int:
    source = Path(args.src).expanduser().resolve()
    if not source.is_dir():
        raise LauncherError(f"--src must be a directory: {source}")
    name = _check_name("dataset name", args.name)
    patterns = [
        pattern.strip()
        for value in (args.include or DATA_DEFAULT_GLOBS)
        for pattern in value.split(",")
        if pattern.strip()
    ]
    files = sorted(
        path
        for path in (source.rglob("*") if args.recursive else source.iterdir())
        if path.is_file()
        and any(fnmatch.fnmatch(path.name, pattern) for pattern in patterns)
        and not _excluded_data(path)
    )
    if not files:
        raise LauncherError(f"No files in {source} match {patterns}.")
    limit = int(args.max_file_mb * 1e6)
    manifest_files = []
    for path in files:
        size = path.stat().st_size
        if size > limit:
            raise LauncherError(f"{path} is {size / 1e6:.1f} MB > --max-file-mb {args.max_file_mb}.")
        digest = hashlib.sha256()
        with path.open("rb") as handle:
            for chunk in iter(lambda handle=handle: handle.read(1 << 20), b""):
                digest.update(chunk)
        manifest_files.append({"path": str(path.relative_to(source)), "bytes": size, "sha256": digest.hexdigest()})
    manifest = {"name": name, "source": str(source), "files": manifest_files, "created_utc": _utc_stamp()}
    prefix = f"data/{name}"
    _print_json(
        "Dataset upload",
        {
            "bucket_uri": f"hf://buckets/{args.bucket}/{prefix}/",
            "container_path": f"{MOUNT}/{prefix}/",
            "files": [(entry["path"], round(entry["bytes"] / 1e6, 2)) for entry in manifest_files],
            "total_mb": round(sum(entry["bytes"] for entry in manifest_files) / 1e6, 2),
            "backend": hub.kind,
        },
    )
    if args.dry_run:
        print("Dry run: nothing uploaded. Cost: $0 (bucket storage only).")
        return 0
    hub.ensure_bucket(args.bucket)
    with tempfile.TemporaryDirectory(prefix="halo-data-") as temporary:
        manifest_path = Path(temporary) / "DATA_MANIFEST.json"
        manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        uploads = [(source / entry["path"], f"{prefix}/{entry['path']}") for entry in manifest_files]
        hub.upload_files(args.bucket, [*uploads, (manifest_path, f"{prefix}/DATA_MANIFEST.json")])
    print(
        f"Uploaded {len(manifest_files)} files to hf://buckets/{args.bucket}/{prefix}/ (mounted at {MOUNT}/{prefix})."
    )
    return 0


def _excluded_data(path: Path) -> bool:
    name = path.name.lower()
    return any(
        fnmatch.fnmatch(name, pattern) for pattern in (".env", ".env.*", "*.pem", "*.key", "*secret*", "*token*")
    )


# ---------------------------------------------------------------------------------------------------------------------
# Job specs
# ---------------------------------------------------------------------------------------------------------------------
def _bootstrap_script(tag: str, out_dir: str, body: str, *, check_halo: bool) -> str:
    """Unpack the overlay, prove the overlay's halo is the one imported, then run ``body`` with its output logged."""
    overlay = f"{MOUNT}/overlay/{tag}.tar.gz"
    halo_check = (
        '"$PY" -c "import sys, halo; f = halo.__file__; print(\'[halo-hf] halo imported from\', f); '
        f"sys.exit(0 if f.startswith('{OVERLAY_ROOT}') else 4)\"\n"
        if check_halo
        else ""
    )
    return (
        "set -euo pipefail\n"
        'echo "[halo-hf] start $(date -u +%Y-%m-%dT%H:%M:%SZ) host=$(hostname)"\n'
        "nvidia-smi --query-gpu=index,name,memory.total --format=csv,noheader || true\n"
        f"test -f {shlex.quote(overlay)} || {{ echo '[halo-hf] missing overlay {overlay}'; exit 3; }}\n"
        f"rm -rf {OVERLAY_ROOT} && mkdir -p {OVERLAY_ROOT}\n"
        f"tar -xzf {shlex.quote(overlay)} -C {OVERLAY_ROOT}\n"
        f"cd {OVERLAY_ROOT}\n"
        'PY="$(command -v python3 || command -v python)"\n'
        f"{halo_check}"
        f"OUT={shlex.quote(out_dir)}\n"
        'mkdir -p "$OUT"\n'
        'cp OVERLAY_MANIFEST.json "$OUT/overlay_manifest.json"\n'
        f'( {body} ) 2>&1 | tee -a "$OUT/job.log"\n'
        'echo "[halo-hf] done $(date -u +%Y-%m-%dT%H:%M:%SZ)"\n'
    )


def _remote_call(command: str, spec: dict[str, Any]) -> str:
    return f'"$PY" competition/hf_jobs/run_halo_hf_jobs.py {command} --spec-b64 {_b64_json(spec)}'


def build_job_spec(
    args: argparse.Namespace,
    *,
    kind: str,
    run_name: str,
    image: str,
    flavor: str,
    out_dir: str,
    body: str,
    check_halo: bool = True,
    extra_env: dict[str, str] | None = None,
) -> dict[str, Any]:
    tag = _check_name("overlay tag", args.overlay_tag)
    timeout_seconds = parse_duration(args.timeout)
    env = {
        "PYTHONPATH": f"{OVERLAY_ROOT}:/workspace:{OVERLAY_ROOT}/unblocksim",
        "HF_HOME": f"{MOUNT}/hf" if args.hf_home_on_bucket else "/tmp/hf",
        "HF_HUB_DISABLE_TELEMETRY": "1",
        "HALO_IN_CONTAINER": "1",
        "HALO_OVERLAY_TAG": tag,
        "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
        "CUDA_DEVICE_MAX_CONNECTIONS": "1",
        "TOKENIZERS_PARALLELISM": "false",
        "WANDB_DISABLED": "true",
        "PYTHONUNBUFFERED": "1",
    }
    env.update(extra_env or {})
    secrets: dict[str, str] = {}
    if getattr(args, "pass_hf_token", False):
        token = read_token()
        if not token and not args.dry_run:
            raise LauncherError("--pass-hf-token needs HF_TOKEN or a stored token.")
        secrets["HF_TOKEN"] = token or "<HF_TOKEN>"
    return {
        "bucket": args.bucket,
        "kind": kind,
        "name": _check_name("job name", f"halo-{kind}-{run_name}"[:96]),
        "image": image,
        "flavor": flavor,
        "timeout_seconds": timeout_seconds,
        "env": env,
        "secrets": secrets,
        "labels": {"project": "halo-v3", "kind": kind, "run": run_name[:60], "overlay": tag[:60]},
        "command": ["bash", "-c", _bootstrap_script(tag, out_dir, body, check_halo=check_halo)],
        "out_dir": out_dir,
    }


def _public_spec(spec: dict[str, Any]) -> dict[str, Any]:
    shown = {key: value for key, value in spec.items() if key != "command"}
    shown["secrets"] = dict.fromkeys(spec.get("secrets") or {}, "***")
    return shown


def launch(
    args: argparse.Namespace,
    hub: Hub,
    spec: dict[str, Any],
    *,
    expected_minutes: float | None,
    remote: dict[str, Any] | None = None,
) -> int:
    rate, rate_source = hub.hourly_rate(spec["flavor"])
    hours = spec["timeout_seconds"] / 3600.0
    estimate = {
        "flavor": spec["flavor"],
        "usd_per_hour": rate,
        "rate_source": rate_source,
        "timeout_hours": round(hours, 3),
        "max_cost_usd_at_timeout": round(rate * hours, 2) if rate is not None else None,
        "expected_minutes": expected_minutes,
        "expected_cost_usd": round(rate * expected_minutes / 60.0, 2)
        if rate is not None and expected_minutes
        else None,
        "guard_max_cost_usd": args.max_cost_usd,
    }
    _print_json("Job spec", _public_spec(spec))
    if remote is not None:
        _print_json("In-container driver spec (passed base64-encoded)", remote)
    print("Container script:\n" + "\n".join("  | " + line for line in spec["command"][2].splitlines()), flush=True)
    _print_json("Cost estimate (billed per minute of runtime; timeout bounds the worst case)", estimate)
    if rate is None:
        raise LauncherError(
            f"Unknown hourly rate for flavor {spec['flavor']!r}; refusing to launch without a cost bound."
        )
    if rate * hours > args.max_cost_usd:
        raise LauncherError(
            f"Worst-case cost ${rate * hours:.2f} exceeds --max-cost-usd {args.max_cost_usd:.2f}; lower --timeout or raise the cap."
        )
    if args.cli_dry_run:
        print(hub.cli_dry_run(spec))
    if args.dry_run:
        print("Dry run: no job submitted, $0 spent.")
        return 0
    listing = hub.bucket_listing(args.bucket, "overlay/")
    if listing is not None and f"overlay/{args.overlay_tag}.tar.gz" not in listing:
        raise LauncherError(
            f"Overlay overlay/{args.overlay_tag}.tar.gz is not in the bucket; run upload-overlay first."
        )
    job_id = hub.run_job(spec)
    print(f"Job {job_id}: outputs -> hf://buckets/{args.bucket}/{spec['out_dir'][len(MOUNT) + 1 :]}/", flush=True)
    print(f"Follow: hf jobs logs -f {job_id}   Inspect: hf jobs inspect {job_id}   Cancel: hf jobs cancel {job_id}")
    if args.wait or args.follow:
        if args.follow:
            hub.logs(job_id, follow=True, tail=None)
        status = hub.wait(job_id, spec["timeout_seconds"] + 600)
        _print_json("Final status", status)
        return 0 if str(status.get("status", "")).upper() in {"COMPLETED", "JOBSTAGE.COMPLETED"} else 1
    return 0


def _data_path(name: str, filename: str) -> str:
    return f"{MOUNT}/data/{_check_name('dataset name', name)}/{filename}"


def _bucket_path(value: str) -> str:
    """Accept /outputs/..., hf://buckets/<bucket>/... or a bucket-relative path; return the container path."""
    if value.lower() in {"none", "base", "-"}:
        return "none"
    if value.startswith("hf://buckets/"):
        parts = value[len("hf://buckets/") :].split("/", 2)
        if len(parts) < 3:
            raise LauncherError(f"Bucket URI {value!r} must be hf://buckets/<owner>/<bucket>/<path>.")
        return f"{MOUNT}/{parts[2]}"
    if value.startswith("/"):
        return value
    if value.split("/", 1)[0] in {"runs", "data", "samples", "evals", "general", "merged", "overlay"}:
        return f"{MOUNT}/{value}"
    if value.count("/") == 1:
        return value  # a Hub model/adapter repo id
    return f"{MOUNT}/{value}"


def _parse_label_paths(value: str) -> dict[str, str]:
    result: dict[str, str] = {}
    for entry in filter(None, (part.strip() for part in value.split(","))):
        label, separator, path = entry.partition("=")
        if not separator or not label.strip() or not path.strip():
            raise LauncherError(f"Expected label=path entries, got {entry!r}.")
        result[_check_name("label", label.strip())] = _bucket_path(path.strip())
    if not result:
        raise LauncherError("Provide at least one label=path entry.")
    return result


def _flavor_workers(flavor: str, requested: int | None) -> int:
    available = FLAVOR_GPUS.get(flavor)
    if available is None:
        raise LauncherError(f"Training needs a GPU flavor among {sorted(FLAVOR_GPUS)}; got {flavor!r}.")
    workers = requested or available
    if not 1 <= workers <= available:
        raise LauncherError(f"--num-workers {workers} does not fit {flavor} ({available} GPUs).")
    return workers


def _canonical_aggregation(value: str) -> str:
    canonical = DILOCO_AGGREGATION_ALIASES.get(value, value)
    if canonical not in DILOCO_AGGREGATIONS:
        raise LauncherError(f"Unsupported --aggregation {value!r}; choose from {DILOCO_AGGREGATION_CHOICES}.")
    return canonical


def _parse_overrides(values: list[str] | None) -> dict[str, Any]:
    overrides: dict[str, Any] = {}
    for value in values or []:
        key, separator, raw = value.partition("=")
        if not separator or not re.fullmatch(r"[a-z_][a-z0-9_]*", key.strip()):
            raise LauncherError(f"--override/--set expects key=value with a snake_case key, got {value!r}.")
        try:
            overrides[key.strip()] = json.loads(raw)
        except json.JSONDecodeError:
            overrides[key.strip()] = raw
    for forbidden in ("dataset", "output_dir"):
        if forbidden in overrides:
            raise LauncherError(f"--override/--set {forbidden}=... is managed by the launcher.")
    return overrides


def cmd_train(args: argparse.Namespace, hub: Hub) -> int:
    run_name = _check_name("run name", args.run_name or f"v3-diloco-{_utc_stamp()}")
    workers = _flavor_workers(args.flavor, args.num_workers)
    out_dir = f"{MOUNT}/runs/{run_name}"
    aggregation = _canonical_aggregation(args.aggregation)
    remote = {
        "run_name": run_name,
        "model": args.model,
        "config": args.config,
        "data_file": _data_path(args.data, args.train_file),
        "num_workers": workers,
        "out_dir": out_dir,
        "sync_every_steps": args.sync_every,
        "outer_lr": args.outer_lr,
        "outer_momentum": args.outer_momentum,
        "aggregation": aggregation,
        "ties_density": args.ties_density,
        "min_quorum": args.min_quorum if args.min_quorum is not None else max(1, workers - 1),
        "quorum_grace_seconds": args.quorum_grace_seconds,
        "round_timeout_seconds": args.round_timeout_seconds,
        "inner_opt_momentum_decay": args.inner_opt_momentum_decay,
        "intermediate_checkpoint_round": args.intermediate_round,
        "shard_seed": args.shard_seed,
        "overrides": _parse_overrides(args.overrides),
        "merge_full": bool(args.merge_full),
        "train_timeout_seconds": max(300, parse_duration(args.timeout) - (1500 if args.merge_full else 600)),
    }
    if args.config.startswith("/") or ".." in Path(args.config).parts:
        raise LauncherError("--config must be a path relative to the repository (it is read from the overlay).")
    if not args.dry_run and not (REPO_ROOT / args.config).is_file():
        raise LauncherError(f"--config {args.config} does not exist locally; the overlay would not contain it.")
    spec = build_job_spec(
        args,
        kind="train",
        run_name=run_name,
        image=args.image or HOPPER_IMAGE,
        flavor=args.flavor,
        out_dir=out_dir,
        body=_remote_call("_remote-train", remote),
    )
    return launch(args, hub, spec, expected_minutes=args.expected_minutes, remote=remote)


def cmd_sample(args: argparse.Namespace, hub: Hub) -> int:
    run_name = _check_name("run name", args.run_name or f"v3-sample-{_utc_stamp()}")
    if not args.replay_prompts and not args.unblocksim_data:
        raise LauncherError("sample needs --replay-prompts and/or --unblocksim-data.")
    out_dir = f"{MOUNT}/samples/{run_name}"
    remote = {
        "run_name": run_name,
        "model": args.model,
        "out_dir": out_dir,
        "replay_prompts": _bucket_path(args.replay_prompts) if args.replay_prompts else None,
        "replay_max_new_tokens": args.replay_max_new_tokens,
        "unblocksim_prompts": _data_path(args.unblocksim_data, args.unblocksim_file) if args.unblocksim_data else None,
        "decisions_file": _data_path(args.unblocksim_data, args.decisions_file)
        if args.unblocksim_data and args.decisions_file
        else None,
        "policies": _parse_label_paths(args.policies),
        "num_samples": args.num_samples,
        "temperature": args.temperature,
        "seed": args.seed,
        "limit": args.limit,
        "batch_size": args.batch_size,
        "max_new_tokens": args.max_new_tokens,
    }
    if args.num_samples < 1 or args.temperature <= 0:
        raise LauncherError("--num-samples must be >= 1 and --temperature > 0 for sampled completions.")
    spec = build_job_spec(
        args,
        kind="sample",
        run_name=run_name,
        image=args.image or HOPPER_IMAGE,
        flavor=args.flavor,
        out_dir=out_dir,
        body=_remote_call("_remote-sample", remote),
    )
    return launch(args, hub, spec, expected_minutes=args.expected_minutes, remote=remote)


def cmd_eval(args: argparse.Namespace, hub: Hub) -> int:
    run_name = _check_name("run name", args.run_name or f"v3-eval-{_utc_stamp()}")
    adapters = _parse_label_paths(args.adapters)
    out_dir = f"{MOUNT}/evals/{run_name}"
    adapter_arg = ",".join(f"{label}={path}" for label, path in adapters.items())
    command = [
        '"$PY"',
        "scripts/competition/eval_unblocksim.py",
        "--model",
        shlex.quote(args.model),
        "--adapters",
        shlex.quote(adapter_arg),
        "--eval-dir",
        shlex.quote(f"{MOUNT}/data/{_check_name('dataset name', args.data)}"),
        "--out-dir",
        '"$OUT"',
        "--seeds",
        shlex.quote(args.seeds),
        "--repeats",
        str(args.repeats),
        "--temperature",
        str(args.temperature),
        "--batch-size",
        str(args.batch_size),
        "--max-new-tokens",
        str(args.max_new_tokens),
        "--expected-count",
        str(args.expected_count),
        "--include-greedy" if args.include_greedy else "--no-include-greedy",
    ]
    if args.splits:
        command += ["--splits", *args.splits]
    spec = build_job_spec(
        args,
        kind="eval",
        run_name=run_name,
        image=args.image or HOPPER_IMAGE,
        flavor=args.flavor,
        out_dir=out_dir,
        body=" ".join(command),
    )
    return launch(args, hub, spec, expected_minutes=args.expected_minutes)


def cmd_general_eval(args: argparse.Namespace, hub: Hub) -> int:
    run_name = _check_name("run name", args.run_name or f"v3-general-{_utc_stamp()}")
    out_dir = f"{MOUNT}/general/{run_name}"
    if bool(args.adapter) == bool(args.ft_model):
        raise LauncherError("general-eval needs exactly one of --adapter (PEFT) or --ft-model (merged checkpoint).")
    common = ["--out-dir", '"$OUT"', "--seed", str(args.seed)]
    if args.benchmarks:
        common += ["--benchmarks", shlex.quote(args.benchmarks)]
    if args.limit_scale != 1.0:
        common += ["--limit-scale", str(args.limit_scale)]
    if args.backend == "hf":
        target = (
            ["--adapter", shlex.quote(_bucket_path(args.adapter))]
            if args.adapter
            else ["--ft-model", shlex.quote(_bucket_path(args.ft_model))]
        )
        body = " ".join(
            [
                '"$PY"',
                "scripts/competition/eval_general.py",
                "--backend",
                "hf",
                "--model",
                shlex.quote(args.model),
                *target,
                "--batch-size",
                str(args.batch_size),
                *common,
            ]
        )
        image = args.image or HOPPER_IMAGE
        check_halo = True
    else:
        extra = args.vllm_extra_args or ""
        base_serve = (
            f"vllm serve {shlex.quote(args.model)} --port 8000 --served-model-name base "
            f"--gpu-memory-utilization {args.gpu_memory_utilization} --max-model-len {args.max_model_len} {extra}"
        )
        if args.adapter:
            adapter = _bucket_path(args.adapter)
            base_serve += (
                f" --enable-lora --max-lora-rank {args.max_lora_rank} --lora-modules ft={shlex.quote(adapter)}"
            )
            ft_url, ft_serve = "http://127.0.0.1:8000/v1", ""
        else:
            ft_serve = (
                f"vllm serve {shlex.quote(_bucket_path(args.ft_model))} --port 8001 --served-model-name ft "
                f"--gpu-memory-utilization {args.gpu_memory_utilization} --max-model-len {args.max_model_len} {extra}"
            )
            ft_url = "http://127.0.0.1:8001/v1"
        wait_ports = "8000" + (" 8001" if ft_serve else "")
        body = (
            f'{base_serve} > "$OUT/vllm_base.log" 2>&1 & PIDS="$!"; '
            + (f'{ft_serve} > "$OUT/vllm_ft.log" 2>&1 & PIDS="$PIDS $!"; ' if ft_serve else "")
            + f'for port in {wait_ports}; do "$PY" -c "import sys, time, urllib.request\n'
            "for _ in range(240):\n"
            "    try:\n"
            "        urllib.request.urlopen(f'http://127.0.0.1:{sys.argv[1]}/health', timeout=5); sys.exit(0)\n"
            "    except Exception:\n"
            "        time.sleep(5)\n"
            'sys.exit(5)" $port; done; '
            + "status=0; "
            + " ".join(
                [
                    '"$PY"',
                    "scripts/competition/eval_general.py",
                    "--backend",
                    "openai",
                    "--base-url",
                    "http://127.0.0.1:8000/v1",
                    "--base-served",
                    "base",
                    "--ft-url",
                    ft_url,
                    "--ft-served",
                    "ft",
                    "--concurrency",
                    str(args.concurrency),
                    *common,
                ]
            )
            + ' || status=$?; kill $PIDS 2>/dev/null || true; exit "$status"'
        )
        image = args.image or VLLM_IMAGE
        check_halo = False
    spec = build_job_spec(
        args,
        kind="general",
        run_name=run_name,
        image=image,
        flavor=args.flavor,
        out_dir=out_dir,
        body=body,
        check_halo=check_halo,
    )
    return launch(args, hub, spec, expected_minutes=args.expected_minutes)


def cmd_merge(args: argparse.Namespace, hub: Hub) -> int:
    adapter = _bucket_path(args.adapter)
    run_name = _check_name("run name", args.run_name or f"merge-{_utc_stamp()}")
    out_dir = args.out_dir or f"{MOUNT}/merged/{run_name}"
    remote = {"model": args.model, "adapter": adapter, "out_dir": out_dir}
    spec = build_job_spec(
        args,
        kind="merge",
        run_name=run_name,
        image=args.image or HOPPER_IMAGE,
        flavor=args.flavor,
        out_dir=out_dir,
        body=_remote_call("_remote-merge", remote),
    )
    return launch(args, hub, spec, expected_minutes=args.expected_minutes, remote=remote)


def cmd_status(args: argparse.Namespace, hub: Hub) -> int:
    for job_id in args.job_ids:
        _print_json(job_id, hub.inspect(job_id))
    return 0


def cmd_logs(args: argparse.Namespace, hub: Hub) -> int:
    hub.logs(args.job_id, follow=args.follow, tail=args.tail)
    return 0


def cmd_wait(args: argparse.Namespace, hub: Hub) -> int:
    status = hub.wait(args.job_id, parse_duration(args.wait_timeout) if args.wait_timeout else None)
    _print_json("Final status", status)
    return 0 if "COMPLETED" in str(status.get("status", status.get("raw", ""))).upper() else 1


# ---------------------------------------------------------------------------------------------------------------------
# In-container drivers (run by the job's bash bootstrap from the unpacked overlay; Python 3.12 there)
# ---------------------------------------------------------------------------------------------------------------------
def _write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True, default=str) + "\n", encoding="utf-8")
    temporary.replace(path)


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _overlay_manifest() -> dict[str, Any]:
    path = REPO_ROOT / "OVERLAY_MANIFEST.json"
    with contextlib.suppress(OSError, ValueError):
        return json.loads(path.read_text(encoding="utf-8"))
    return {}


def _gpu_inventory() -> list[str]:
    with contextlib.suppress(Exception):
        import torch  # noqa: PLC0415 -- container-only.

        return [torch.cuda.get_device_name(index) for index in range(torch.cuda.device_count())]
    return []


def _read_groups(path: Path) -> list[bytes]:
    """Validated raw JSONL lines of an offline GRPO group file (variable group sizes allowed)."""
    lines: list[bytes] = []
    with path.open("rb") as source:
        for number, line in enumerate(source, start=1):
            if not line.strip():
                continue
            row = json.loads(line)
            prompt, completions, rewards = row.get("prompt"), row.get("completions"), row.get("rewards")
            if (
                not isinstance(prompt, (str, list))
                or not isinstance(completions, list)
                or not isinstance(rewards, list)
            ):
                raise ValueError(f"{path}:{number} needs prompt (string or messages), completions and rewards.")
            if not completions or len(completions) != len(rewards):
                raise ValueError(f"{path}:{number} has {len(completions)} completions and {len(rewards)} rewards.")
            if any(not isinstance(value, (int, float)) or not math.isfinite(float(value)) for value in rewards):
                raise ValueError(f"{path}:{number} has a non-finite reward.")
            lines.append(line if line.endswith(b"\n") else line + b"\n")
    if not lines:
        raise ValueError(f"No training groups in {path}.")
    return lines


def _write_iid_shards(lines: list[bytes], workers: int, seed: int, shard_dir: Path) -> list[dict[str, Any]]:
    """Seeded shuffle then round-robin, truncated to equal shard sizes so every worker runs the same step count."""
    import random  # noqa: PLC0415

    order = list(range(len(lines)))
    random.Random(seed).shuffle(order)
    per_worker = len(order) // workers
    if per_worker < 1:
        raise ValueError(f"{len(lines)} groups cannot feed {workers} workers.")
    shards = []
    shard_dir.mkdir(parents=True, exist_ok=True)
    for worker in range(workers):
        selected = order[worker::workers][:per_worker]
        path = shard_dir / f"worker_{worker:02d}.jsonl"
        with path.open("wb") as target:
            for index in selected:
                target.write(lines[index])
        families: dict[str, int] = {}
        for index in selected:
            metadata = json.loads(lines[index]).get("metadata") or {}
            family = str(metadata.get("task_family", metadata.get("source", "unknown")))
            families[family] = families.get(family, 0) + 1
        shards.append({"worker": worker, "path": str(path), "groups": len(selected), "families": families})
    return shards


def remote_train(spec: dict[str, Any]) -> int:
    """Shard data, write per-worker configs, run ``halo.distributed.diloco_local``, publish adapters to the bucket."""
    import yaml  # noqa: PLC0415 -- container-only.

    import halo  # noqa: PLC0415 -- container-only; the bootstrap already asserted the overlay copy.
    from halo.distributed import diloco_local  # noqa: PLC0415

    started = time.monotonic()
    if not str(halo.__file__).startswith(OVERLAY_ROOT):
        raise RuntimeError(f"halo resolved to {halo.__file__}, not the overlay at {OVERLAY_ROOT}.")
    run_name, workers = spec["run_name"], int(spec["num_workers"])
    out_dir = Path(spec["out_dir"])
    work = Path("/tmp/halo-run") / run_name
    sync_dir = work / "diloco_sync"
    work.mkdir(parents=True, exist_ok=True)
    data_file = Path(spec["data_file"])
    if not data_file.is_file():
        raise FileNotFoundError(f"Training data {data_file} is not in the bucket; run upload-data first.")

    from huggingface_hub import snapshot_download  # noqa: PLC0415 -- container-only; prefetch once for all workers.

    snapshot_download(spec["model"])
    lines = _read_groups(data_file)
    shards = _write_iid_shards(lines, workers, int(spec["shard_seed"]), work / "shards")
    first_prompt = json.loads(lines[0])["prompt"]

    base_config = yaml.safe_load((REPO_ROOT / spec["config"]).read_text(encoding="utf-8"))
    if not isinstance(base_config, dict):
        raise TypeError(f"{spec['config']} must be a YAML mapping.")
    base_config.update(spec.get("overrides") or {})
    base_config["model_name_or_path"] = spec["model"]
    if isinstance(first_prompt, list):
        # Message-list rows (replay mix) carry their own system turn and suffix.
        base_config["system_prompt"] = None
        base_config["prompt_suffix"] = ""
    per_step_groups = int(base_config.get("per_device_train_batch_size", 1)) * int(
        base_config.get("gradient_accumulation_steps", 1)
    )
    epochs = float(base_config.get("num_train_epochs", 1.0))
    max_steps = int(base_config.get("max_steps", -1) or -1)
    steps = max_steps if max_steps > 0 else math.ceil(shards[0]["groups"] * epochs / per_step_groups)
    sync_every = int(spec["sync_every_steps"])
    expected_rounds = steps // sync_every + (1 if steps % sync_every else 0)
    worker_configs = []
    for shard in shards:
        config = dict(base_config)
        config.update(
            {
                "dataset": shard["path"],
                "test_size": None,
                "eval_strategy": "no",
                "save_strategy": "no",
                "report_to": "none",
                "output_dir": str(work / "workers" / f"worker_{shard['worker']:02d}"),
            }
        )
        path = work / "configs" / f"worker_{shard['worker']}.yaml"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
        worker_configs.append(str(path))

    launcher = {
        "run_id": run_name,
        "cwd": str(REPO_ROOT),
        "training_script": OFFLINE_SCRIPT,
        "training_config": worker_configs[0],
    }
    command = diloco_local._automatic_training_command(launcher, REPO_ROOT)
    if command is None or worker_configs[0] not in command:
        raise RuntimeError("halo.distributed.diloco_local did not build the expected training command.")
    command = [
        argument if argument != worker_configs[0] else str(work / "configs" / "worker_{worker_id}.yaml")
        for argument in command
    ]
    diloco = {
        "sync_dir": str(sync_dir),
        "sync_every_steps": sync_every,
        "outer_lr": spec["outer_lr"],
        "outer_momentum": spec["outer_momentum"],
        "aggregation": _canonical_aggregation(spec["aggregation"]),
        "ties_density": spec["ties_density"],
        "min_quorum": min(int(spec["min_quorum"]), workers),
        "quorum_grace_seconds": spec["quorum_grace_seconds"],
        "round_timeout_seconds": spec["round_timeout_seconds"],
        "inner_opt_momentum_decay": spec["inner_opt_momentum_decay"],
    }
    if spec.get("intermediate_checkpoint_round"):
        diloco["intermediate_checkpoint_round"] = int(spec["intermediate_checkpoint_round"])
    local_config = {
        "run_id": run_name,
        "cwd": str(REPO_ROOT),
        "command": command,
        "diloco": diloco,
        "env": {
            "PYTHONPATH": f"{OVERLAY_ROOT}:/workspace:{OVERLAY_ROOT}/unblocksim",
            "TMPDIR": str(work / "tmp"),
            "WANDB_DISABLED": "true",
            "TOKENIZERS_PARALLELISM": "false",
        },
    }
    (work / "tmp").mkdir(parents=True, exist_ok=True)
    local_config_path = work / "local-diloco.json"
    _write_json(local_config_path, local_config)
    plan = {
        "run_name": run_name,
        "workers": workers,
        "shards": shards,
        "steps_per_worker": steps,
        "groups_per_optimizer_step": per_step_groups,
        "expected_rounds": expected_rounds,
        "data_file": str(data_file),
        "data_sha256": _file_sha256(data_file),
        "config": spec["config"],
        "overrides": spec.get("overrides") or {},
        "diloco": diloco,
        "message_list_prompts": isinstance(first_prompt, list),
    }
    _write_json(out_dir / "train_plan.json", plan)
    print("[halo-hf] train plan " + json.dumps(plan, sort_keys=True, default=str), flush=True)
    for path in worker_configs:
        shutil.copy2(path, out_dir / Path(path).name)

    process = subprocess.Popen(
        [
            sys.executable,
            "-m",
            "halo.distributed.diloco_local",
            "--num-workers",
            str(workers),
            "--config",
            str(local_config_path),
        ],
        cwd=REPO_ROOT,
        start_new_session=True,
    )
    try:
        return_code = process.wait(timeout=int(spec["train_timeout_seconds"]))
    except subprocess.TimeoutExpired:
        os.killpg(process.pid, signal.SIGTERM)
        with contextlib.suppress(subprocess.TimeoutExpired):
            process.wait(timeout=30)
        with contextlib.suppress(ProcessLookupError):
            os.killpg(process.pid, signal.SIGKILL)
        return_code = 124
    train_seconds = time.monotonic() - started

    published, rounds = _publish_diloco(sync_dir, out_dir)
    merge_error_summary = _summarize_lora_product_merge_error(rounds)
    final_adapter = out_dir / "final_adapter"
    summary: dict[str, Any] = {
        **plan,
        "status": "completed" if return_code == 0 and (final_adapter / "adapter_config.json").is_file() else "failed",
        "return_code": return_code,
        "train_wall_seconds": round(train_seconds, 1),
        "published": published,
        "rounds_completed": len(rounds),
        "lora_product_merge_error": merge_error_summary,
        "final_adapter": str(final_adapter) if final_adapter.is_dir() else None,
        "overlay": _overlay_manifest(),
        "gpus": _gpu_inventory(),
        "halo_file": str(halo.__file__),
    }
    if summary["status"] == "completed" and spec.get("merge_full"):
        merge_started = time.monotonic()
        summary["merged_bf16"] = merge_adapter(spec["model"], str(final_adapter), str(out_dir / "merged_bf16"))
        summary["merge_wall_seconds"] = round(time.monotonic() - merge_started, 1)
    _write_json(out_dir / "diloco_summary.json", summary)
    print(
        "[halo-hf] train summary "
        + json.dumps(
            {
                key: summary[key]
                for key in ("status", "return_code", "rounds_completed", "lora_product_merge_error", "final_adapter")
            }
        ),
        flush=True,
    )
    return 0 if summary["status"] == "completed" else (return_code or 1)


def _summarize_lora_product_merge_error(rounds: list[dict[str, Any]]) -> dict[str, Any]:
    """Summarize ``lora_product_merge_error`` across merged DiLoCo rounds for the run summary JSON."""
    per_round: list[dict[str, Any]] = []
    values: list[float] = []
    max_values: list[float] = []
    for record in rounds:
        metrics = record.get("metrics") if isinstance(record, dict) else None
        if not isinstance(metrics, dict) or "lora_product_merge_error" not in metrics:
            continue
        value = float(metrics["lora_product_merge_error"])
        if not math.isfinite(value):
            continue
        entry: dict[str, Any] = {"round": record.get("round", metrics.get("round")), "lora_product_merge_error": value}
        values.append(value)
        pair_max = metrics.get("lora_product_merge_error_max")
        if isinstance(pair_max, (int, float)) and not isinstance(pair_max, bool) and math.isfinite(float(pair_max)):
            entry["lora_product_merge_error_max"] = float(pair_max)
            max_values.append(float(pair_max))
        if "lora_pair_count" in metrics:
            entry["lora_pair_count"] = int(metrics["lora_pair_count"])
        per_round.append(entry)
    return {
        "rounds_with_metric": len(values),
        "mean": sum(values) / len(values) if values else None,
        "max": max(values) if values else None,
        "last": values[-1] if values else None,
        "worst_pair_max": max(max_values) if max_values else None,
        "per_round": per_round,
    }


def _publish_diloco(sync_dir: Path, out_dir: Path) -> tuple[list[str], list[dict[str, Any]]]:
    """Copy adapters and round metadata (not the large .pt round records) from local sync state to the bucket."""
    published: list[str] = []
    rounds: list[dict[str, Any]] = []
    if not sync_dir.is_dir():
        return published, rounds
    for path in sorted(sync_dir.glob("round_*")):
        meta = path / "merged_meta.json"
        if meta.is_file():
            with contextlib.suppress(OSError, ValueError):
                rounds.append(json.loads(meta.read_text(encoding="utf-8")))
            shutil.copy2(meta, _ensure_parent(out_dir / path.name / "merged_meta.json"))
        adapter = path / "merged_adapter"
        if adapter.is_dir():
            shutil.copytree(adapter, out_dir / path.name / "merged_adapter", dirs_exist_ok=True)
            published.append(f"{path.name}/merged_adapter")
    if rounds:
        _write_json(out_dir / "rounds.json", rounds)
    final = sync_dir / "final_adapter"
    if final.is_dir():
        shutil.copytree(final, out_dir / "final_adapter", dirs_exist_ok=True)
        published.append("final_adapter")
    return published, rounds


def _ensure_parent(path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


def merge_adapter(model_id: str, adapter: str, out_dir: str) -> dict[str, Any]:
    """Fold a PEFT adapter into a full BF16 checkpoint servable by vLLM (safetensors + processor files)."""
    import torch  # noqa: PLC0415 -- container-only.
    from peft import PeftModel  # noqa: PLC0415
    from transformers import AutoModelForImageTextToText, AutoProcessor  # noqa: PLC0415

    target = Path(out_dir)
    target.mkdir(parents=True, exist_ok=True)
    model = AutoModelForImageTextToText.from_pretrained(model_id, dtype=torch.bfloat16, device_map={"": 0})
    merged = PeftModel.from_pretrained(model, adapter, is_trainable=False).merge_and_unload()
    merged.save_pretrained(target, safe_serialization=True, max_shard_size="5GB")
    AutoProcessor.from_pretrained(model_id).save_pretrained(target)
    info = {
        "base_model": model_id,
        "adapter": adapter,
        "adapter_config_sha256": _file_sha256(Path(adapter) / "adapter_config.json"),
        "out_dir": str(target),
        "files": sorted(path.name for path in target.iterdir()),
    }
    _write_json(target / "MERGE_INFO.json", info)
    return info


def remote_merge(spec: dict[str, Any]) -> int:
    info = merge_adapter(spec["model"], spec["adapter"], spec["out_dir"])
    print("[halo-hf] merged " + json.dumps(info), flush=True)
    return 0


def _action_rewards_from_group(row: dict[str, Any], parse_response: Any) -> dict[str, float]:
    rewards: dict[str, float] = {}
    for completion, reward in zip(row.get("completions", []), row.get("rewards", []), strict=False):
        parsed = parse_response(completion) if isinstance(completion, str) else None
        if parsed is not None:
            rewards.setdefault(parsed["action"], float(reward))
    return rewards


def remote_sample(spec: dict[str, Any]) -> int:
    """Greedy base completions for replay prompts and K sampled UnblockSim completions per policy."""
    sys.path.insert(0, str(REPO_ROOT / "scripts" / "competition"))
    import eval_unblocksim as eu  # noqa: PLC0415 -- container-only, from the overlay.

    started = time.monotonic()
    out_dir = Path(spec["out_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    policies: dict[str, str] = spec["policies"]
    adapters = {label: path for label, path in policies.items() if path != "none"}
    base_labels = [label for label, path in policies.items() if path == "none"]
    generator = eu.HFGenerator(spec["model"], adapters)
    summary: dict[str, Any] = {"spec": spec, "overlay": _overlay_manifest(), "gpus": _gpu_inventory()}

    if spec.get("replay_prompts"):
        rows = eu.load_jsonl(Path(spec["replay_prompts"]))
        messages = {}
        for row in rows:
            if not isinstance(row.get("id"), str) or not isinstance(row.get("messages"), list):
                raise ValueError("Replay prompt rows need a string id and a messages list (build_replay_dataset.py).")
            messages[row["id"]] = row["messages"]
        responses = generator.generate(
            eu.BASE_LABEL,
            messages,
            temperature=0.0,
            seed=0,
            max_new_tokens=int(spec["replay_max_new_tokens"]),
            batch_size=int(spec["batch_size"]),
        )
        target = out_dir / "replay_completions.jsonl"
        with target.open("w", encoding="utf-8") as output:
            for row in rows:
                record = {
                    **row,
                    "completion": responses[row["id"]],
                    "generator": {"model": spec["model"], "temperature": 0.0},
                }
                output.write(json.dumps(record, ensure_ascii=False) + "\n")
        summary["replay"] = {"rows": len(rows), "file": str(target), "sha256": _file_sha256(target)}

    if spec.get("unblocksim_prompts"):
        rows = eu.load_jsonl(Path(spec["unblocksim_prompts"]))
        decisions: dict[str, dict[str, float]] = {}
        if spec.get("decisions_file") and Path(spec["decisions_file"]).is_file():
            for decision in eu.load_jsonl(Path(spec["decisions_file"])):
                decisions[str(decision["id"])] = {
                    k: float(v) for k, v in decision["counterfactuals"]["action_rewards"].items()
                }
        prompts: dict[str, Any] = {}
        action_rewards: dict[str, dict[str, float]] = {}
        for row in rows:
            metadata = row.get("metadata") or {}
            if metadata.get("replay"):
                continue
            decision_id = str(metadata.get("decision_id", row.get("id")))
            prompts[decision_id] = row["prompt"]
            action_rewards[decision_id] = decisions.get(decision_id) or _action_rewards_from_group(
                row, eu.parse_response
            )
        keys = sorted(prompts, key=lambda key: hashlib.sha256(f"{spec['seed']}:{key}".encode()).hexdigest())
        if spec.get("limit"):
            keys = keys[: int(spec["limit"])]
        target = out_dir / "unblocksim_samples.jsonl"
        counts: dict[str, dict[str, int]] = {}
        with target.open("w", encoding="utf-8") as output:
            for label in [*base_labels, *adapters]:
                generator_label = eu.BASE_LABEL if label in base_labels else label
                counts[label] = {"samples": 0, "valid": 0}
                for index in range(int(spec["num_samples"])):
                    seed = int(spec["seed"]) + 1000 * index
                    messages = {
                        key: prompts[key] if isinstance(prompts[key], list) else eu.build_messages(prompts[key])
                        for key in keys
                    }
                    responses = generator.generate(
                        generator_label,
                        messages,
                        temperature=float(spec["temperature"]),
                        seed=seed,
                        max_new_tokens=int(spec["max_new_tokens"]),
                        batch_size=int(spec["batch_size"]),
                    )
                    for key in keys:
                        parsed = eu.parse_response(responses[key])
                        action = parsed["action"] if parsed else None
                        r_phys = action_rewards.get(key, {}).get(action) if action else None
                        record = {
                            "id": key,
                            "policy": label,
                            "sample_index": index,
                            "sample_key": f"{label}:{index}",
                            "seed": seed,
                            "temperature": float(spec["temperature"]),
                            "prompt": prompts[key],
                            "completion": responses[key],
                            "valid": parsed is not None,
                            "action": action,
                            "r_phys": r_phys,
                        }
                        output.write(json.dumps(record, ensure_ascii=False) + "\n")
                        counts[label]["samples"] += 1
                        counts[label]["valid"] += int(parsed is not None)
                    output.flush()
                    print(f"[halo-hf] sampled {label} #{index} ({len(keys)} prompts)", flush=True)
        summary["unblocksim"] = {
            "prompts": len(keys),
            "file": str(target),
            "per_policy": counts,
            "sha256": _file_sha256(target),
        }
    summary["wall_seconds"] = round(time.monotonic() - started, 1)
    _write_json(out_dir / "sample_summary.json", summary)
    return 0


# ---------------------------------------------------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------------------------------------------------
def _add_common(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--bucket", default=DEFAULT_BUCKET, help=f"HF Storage Bucket (default {DEFAULT_BUCKET}).")
    parser.add_argument(
        "--hub-backend", choices=("auto", "sdk", "cli"), default="auto", help="huggingface_hub SDK, hf CLI, or auto."
    )
    parser.add_argument("--dry-run", action="store_true", help="Print the plan and cost; submit/upload nothing.")


def _add_job(parser: argparse.ArgumentParser, *, flavor: str, timeout: str, max_cost: float) -> None:
    _add_common(parser)
    parser.add_argument("--overlay-tag", required=True, help="Tag printed by upload-overlay (overlay/<tag>.tar.gz).")
    parser.add_argument("--run-name", help="Output folder name under /outputs/<kind>/ (default: timestamped).")
    parser.add_argument("--flavor", default=flavor, help=f"HF Jobs hardware flavor (default {flavor}).")
    parser.add_argument("--image", help="Container image (default: Halo hopper-1.3.0, or the vLLM image).")
    parser.add_argument("--model", default=DEFAULT_MODEL, help="Base model Hub ID.")
    parser.add_argument("--timeout", default=timeout, help=f"Job timeout, e.g. 90m or 3h (default {timeout}).")
    parser.add_argument(
        "--max-cost-usd",
        type=float,
        default=max_cost,
        help=f"Refuse when rate x timeout exceeds this (default {max_cost}).",
    )
    parser.add_argument("--expected-minutes", type=float, help="Expected runtime, for the expected-cost line.")
    parser.add_argument("--hf-home-on-bucket", action="store_true", help="Cache models in /outputs/hf, not /tmp/hf.")
    parser.add_argument("--pass-hf-token", action="store_true", help="Pass HF_TOKEN to the job as a secret.")
    parser.add_argument("--cli-dry-run", action="store_true", help="Also run `hf jobs run --dry-run` on the spec.")
    parser.add_argument("--wait", action="store_true", help="Block until the job finishes.")
    parser.add_argument("--follow", action="store_true", help="Stream logs, then wait.")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True, metavar="COMMAND")

    overlay = commands.add_parser("upload-overlay", help="Pack tracked Halo sources and upload overlay/<tag>.tar.gz.")
    _add_common(overlay)
    overlay.add_argument("--tag", help="Overlay tag (default <git-sha>-<utc>).")
    overlay.add_argument("--from-head", action="store_true", help="Use `git archive HEAD` instead of the worktree.")
    overlay.add_argument("--extra-path", action="append", help="Extra repo-relative path to include (repeatable).")
    overlay.add_argument("--list-files", action="store_true", help="Print every packed path.")

    data = commands.add_parser("upload-data", help="Upload a dataset directory to data/<name>/.")
    _add_common(data)
    data.add_argument("--src", required=True, help="Local directory with the dataset files.")
    data.add_argument("--name", required=True, help="Dataset name (bucket folder data/<name>/).")
    data.add_argument("--include", action="append", help="Comma-separated globs (default *.jsonl,*.json).")
    data.add_argument("--recursive", action="store_true", help="Include matching files in subdirectories.")
    data.add_argument("--max-file-mb", type=float, default=2000.0, help="Per-file size guard (default 2000 MB).")

    train = commands.add_parser("train", help="Halo-DiLoCo (one worker per GPU) on h200x4 by default.")
    _add_job(train, flavor="h200x4", timeout="2h30m", max_cost=60.0)
    train.add_argument("--data", required=True, help="Dataset name uploaded with upload-data.")
    train.add_argument("--train-file", default="train_offline_grpo.jsonl", help="Group JSONL inside data/<name>/.")
    train.add_argument("--config", default=DEFAULT_TRAIN_CONFIG, help="Repo-relative Halo offline GRPO YAML.")
    train.add_argument(
        "--override",
        "--set",
        dest="overrides",
        action="append",
        help="YAML override key=value (JSON-parsed; repeatable), e.g. --override kl_beta=0.04.",
    )
    train.add_argument("--num-workers", type=int, help="DiLoCo workers (default: one per GPU of the flavor).")
    train.add_argument("--sync-every", type=int, default=50, help="Inner steps per DiLoCo round (default 50).")
    train.add_argument("--outer-lr", type=float, default=0.7)
    train.add_argument("--outer-momentum", type=float, default=0.9)
    train.add_argument(
        "--aggregation",
        choices=DILOCO_AGGREGATION_CHOICES,
        default="lora_stack_svd",
        help=(
            "DiLoCo aggregation: lora_stack_svd (default), ties_nesterov (alias ties), "
            "nesterov_mean (alias mean), or eval_weighted."
        ),
    )
    train.add_argument("--ties-density", type=float, default=0.8)
    train.add_argument("--min-quorum", type=int, help="Workers needed per round (default workers-1).")
    train.add_argument("--quorum-grace-seconds", type=float, default=5.0)
    train.add_argument("--round-timeout-seconds", type=float, default=300.0)
    train.add_argument(
        "--inner-opt-momentum-decay",
        "--inner-momentum-decay",
        dest="inner_opt_momentum_decay",
        type=float,
        default=0.5,
        help="Inner Adam exp_avg decay after each outer sync (default 0.5; re-gauging resets factor orientation).",
    )
    train.add_argument("--intermediate-round", type=int, help="Also save round_<N>/merged_adapter.")
    train.add_argument("--shard-seed", type=int, default=17, help="IID shard shuffle seed (default 17).")
    train.add_argument("--merge-full", action="store_true", help="Also save a merged BF16 checkpoint for vLLM.")

    sample = commands.add_parser("sample", help="Replay greedy completions and/or K sampled UnblockSim completions.")
    _add_job(sample, flavor="h200", timeout="2h", max_cost=15.0)
    sample.add_argument(
        "--replay-prompts",
        help="Replay prompt JSONL (build_replay_dataset.py), e.g. data/replay/replay_prompts.jsonl.",
    )
    sample.add_argument("--replay-max-new-tokens", type=int, default=768)
    sample.add_argument("--unblocksim-data", help="Dataset name holding the UnblockSim prompts.")
    sample.add_argument("--unblocksim-file", default="train_offline_grpo.jsonl", help="Prompt file in that dataset.")
    sample.add_argument("--decisions-file", help="Optional train decisions JSONL there, for exact R_phys.")
    sample.add_argument(
        "--policies", default="base=none", help="label=adapter list, e.g. base=none,v2=runs/v2/final_adapter."
    )
    sample.add_argument("--num-samples", type=int, default=4, help="Samples per prompt and policy (default 4).")
    sample.add_argument("--temperature", type=float, default=0.9, help="Sampling temperature (default 0.9).")
    sample.add_argument("--seed", type=int, default=1234)
    sample.add_argument("--limit", type=int, help="Use only the first N prompts (seeded hash order).")
    sample.add_argument("--batch-size", type=int, default=64)
    sample.add_argument("--max-new-tokens", type=int, default=160)

    evaluate = commands.add_parser("eval", help="UnblockSim eval over several adapters (greedy + sampled repeats).")
    _add_job(evaluate, flavor="h200", timeout="2h", max_cost=15.0)
    evaluate.add_argument("--data", required=True, help="Dataset name with eval_*_decisions.jsonl and eval_*.jsonl.")
    evaluate.add_argument(
        "--adapters",
        required=True,
        help="label=adapter list, e.g. base=none,v2=runs/v2/final_adapter,v3=runs/v3/final_adapter.",
    )
    evaluate.add_argument("--seeds", default="17,29,41")
    evaluate.add_argument("--repeats", type=int, default=3)
    evaluate.add_argument("--temperature", type=float, default=0.7)
    evaluate.add_argument("--include-greedy", action=argparse.BooleanOptionalAction, default=True)
    evaluate.add_argument("--batch-size", type=int, default=64)
    evaluate.add_argument("--max-new-tokens", type=int, default=160)
    evaluate.add_argument("--expected-count", type=int, default=0, help="Required ID/OOD size (0 = any).")
    evaluate.add_argument("--splits", nargs="+", choices=("id", "ood_dev", "ood"))

    general = commands.add_parser("general-eval", help="General-capability preservation: base vs fine-tuned.")
    _add_job(general, flavor="h200", timeout="2h", max_cost=15.0)
    general.add_argument("--backend", choices=("hf", "vllm"), default="hf", help="hf (hopper image) or vllm image.")
    general.add_argument("--adapter", help="PEFT adapter (bucket path like runs/v3/final_adapter, or Hub ID).")
    general.add_argument("--ft-model", help="Merged fine-tuned checkpoint (e.g. runs/v3/merged_bf16).")
    general.add_argument("--benchmarks", help="Comma list: gsm8k,mmlu,ifeval,tool_use,leakage (default all).")
    general.add_argument("--limit-scale", type=float, default=1.0, help="Scale every benchmark size (smoke runs).")
    general.add_argument("--seed", type=int, default=17)
    general.add_argument("--batch-size", type=int, default=48)
    general.add_argument("--concurrency", type=int, default=64, help="HTTP concurrency for the vLLM backend.")
    general.add_argument("--gpu-memory-utilization", type=float, default=0.42)
    general.add_argument("--max-model-len", type=int, default=8192)
    general.add_argument("--max-lora-rank", type=int, default=32)
    general.add_argument("--vllm-extra-args", help="Extra `vllm serve` arguments (quoted string).")

    merge = commands.add_parser("merge", help="Merge a PEFT adapter into a BF16 checkpoint in the bucket.")
    _add_job(merge, flavor="h200", timeout="45m", max_cost=10.0)
    merge.add_argument("--adapter", required=True, help="Adapter path in the bucket, e.g. runs/v3/final_adapter.")
    merge.add_argument("--out-dir", help="Container output dir (default /outputs/merged/<run>).")

    status = commands.add_parser("status", help="Inspect jobs.")
    _add_common(status)
    status.add_argument("job_ids", nargs="+")
    logs = commands.add_parser("logs", help="Print or follow a job's logs.")
    _add_common(logs)
    logs.add_argument("job_id")
    logs.add_argument("--follow", "-f", action="store_true")
    logs.add_argument("--tail", type=int)
    wait = commands.add_parser("wait", help="Wait for a job to finish.")
    _add_common(wait)
    wait.add_argument("job_id")
    wait.add_argument("--wait-timeout", help="Give up after this long, e.g. 3h.")

    for hidden in ("_remote-train", "_remote-sample", "_remote-merge"):
        remote = commands.add_parser(hidden)
        remote.add_argument("--spec-b64", required=True)
    return parser


COMMANDS = {
    "upload-overlay": cmd_upload_overlay,
    "upload-data": cmd_upload_data,
    "train": cmd_train,
    "sample": cmd_sample,
    "eval": cmd_eval,
    "general-eval": cmd_general_eval,
    "merge": cmd_merge,
    "status": cmd_status,
    "logs": cmd_logs,
    "wait": cmd_wait,
}
REMOTE_COMMANDS = {"_remote-train": remote_train, "_remote-sample": remote_sample, "_remote-merge": remote_merge}


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.command in REMOTE_COMMANDS:
        return REMOTE_COMMANDS[args.command](_from_b64_json(args.spec_b64))
    try:
        hub = Hub(args.hub_backend, dry_run=bool(getattr(args, "dry_run", False)))
        print(
            f"[halo-hf] backend={hub.kind} bucket={args.bucket} token={'found' if hub.token else 'missing'}",
            flush=True,
        )
        return COMMANDS[args.command](args, hub)
    except LauncherError as error:
        print(f"error: {error}", file=sys.stderr)
        return 2
    except KeyboardInterrupt:
        print("interrupted", file=sys.stderr)
        return 130


if __name__ == "__main__":
    raise SystemExit(main())
