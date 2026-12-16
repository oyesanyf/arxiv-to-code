"""
Isolated Subprocess Execution Runner (`sandbox_runner.py`).

Provides a single timeout-bounded, secret-scrubbed subprocess execution boundary
for evaluating generated and mutated Python modules without in-process `exec()`,
shared `sys.modules` pollution, or cross-thread `tracemalloc` races.

Security note:
    A plain subprocess still shares the host filesystem and network stack.
    AST filtering in `llm_verifier.py` plus scrubbed environment variables are
    defense-in-depth, NOT a full OS security sandbox. Untrusted LLM-generated
    candidates should run inside an OS-level container (`container_runner`, e.g.
    Docker or Linux `bwrap`) or require explicit opt-in via
    `allow_unsandboxed=True` / `ARXIV_TO_CODE_ALLOW_UNSANDBOXED_EXEC=1`.
"""

from __future__ import annotations

import json
import math
import os
import platform
import secrets
import shlex
import subprocess
import sys
import tempfile
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

_WIN_CREATE_NO_WINDOW: int = 0x08000000 if platform.system() == "Windows" else 0

SCRUBBED_ENV_ALLOWLIST: Tuple[str, ...] = (
    "PATH",
    "PATHEXT",
    "SYSTEMROOT",
    "WINDIR",
    "COMSPEC",
    "TEMP",
    "TMP",
    "TMPDIR",
    "LOCALAPPDATA",
    "USERPROFILE",
    "HOME",
    "LANG",
    "LC_ALL",
    "PYTHONPATH",
    "PYTHONHOME",
    "VIRTUAL_ENV",
    "CONDA_PREFIX",
)

_TRUTHY = frozenset({"1", "true", "yes", "on"})


def build_scrubbed_subprocess_env(extra: Optional[Mapping[str, str]] = None) -> Dict[str, str]:
    """Builds a minimal subprocess environment stripped of host secrets and API tokens."""
    env: Dict[str, str] = {}
    for key in SCRUBBED_ENV_ALLOWLIST:
        val = os.environ.get(key)
        if val is not None:
            env[key] = val
    env["PYTHONIOENCODING"] = "utf-8"
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    if extra:
        for k, v in extra.items():
            env[str(k)] = str(v)
    return env


def is_unsandboxed_exec_allowed(
    allow_unsandboxed: bool = False,
    container_runner: Optional[str] = None,
) -> bool:
    """Returns True when either a container runner is configured or opt-in is granted."""
    effective_runner = (
        container_runner
        if container_runner is not None
        else os.environ.get("ARXIV_TO_CODE_CONTAINER_RUNNER", "")
    )
    if effective_runner and effective_runner.strip():
        return True
    if allow_unsandboxed:
        return True
    env_flag = os.environ.get("ARXIV_TO_CODE_ALLOW_UNSANDBOXED_EXEC", "").strip().lower()
    return env_flag in _TRUTHY


def ensure_exec_allowed(
    *,
    untrusted_llm: bool = False,
    allow_unsandboxed: bool = False,
    container_runner: Optional[str] = None,
    operation: str = "candidate execution",
) -> None:
    """Raises PermissionError when untrusted LLM code execution lacks opt-in or containerization."""
    if not untrusted_llm:
        return
    if is_unsandboxed_exec_allowed(
        allow_unsandboxed=allow_unsandboxed,
        container_runner=container_runner,
    ):
        return
    raise PermissionError(
        f"Refusing to execute untrusted LLM-generated code for {operation} without OS-level "
        "container isolation. Pass --allow-unsandboxed-exec (or set "
        "ARXIV_TO_CODE_ALLOW_UNSANDBOXED_EXEC=1) to acknowledge subprocess-only execution, "
        "or configure a container_runner."
    )


@dataclass
class SandboxRunResult:
    """Outcome of a single isolated subprocess run."""

    ok: bool
    exit_code: int
    timed_out: bool
    stdout: str
    stderr: str
    wall_time_ms: float
    payload: Optional[Dict[str, Any]] = None
    error: Optional[str] = None
    warnings: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def _validate_rel_path(rel_path: str) -> Path:
    p = Path(rel_path)
    if p.is_absolute() or p.drive or ".." in p.parts:
        raise ValueError(f"Invalid relative sandbox file path: {rel_path!r}")
    return p


def _wrap_command_with_container(
    cmd: Sequence[str],
    workdir: Path,
    container_runner: Optional[str],
) -> List[str]:
    if not container_runner or not container_runner.strip():
        return list(cmd)
    tokens = [tok.strip('"').strip("'") for tok in shlex.split(container_runner.strip(), posix=(os.name != "nt"))]
    expanded = [tok.replace("{workdir}", str(workdir)) for tok in tokens if tok]
    return [*expanded, *cmd]


def run_python_script_isolated(
    script_code: str,
    args: Sequence[str] = (),
    *,
    files: Optional[Mapping[str, str]] = None,
    timeout_sec: float = 15.0,
    extra_env: Optional[Mapping[str, str]] = None,
    container_runner: Optional[str] = None,
    parse_last_json_line: bool = True,
    result_file_rel: Optional[str] = None,
) -> SandboxRunResult:
    """Writes `script_code` and auxiliary `files` to a fresh temp dir and executes with timeout."""
    t0 = time.perf_counter()
    token = secrets.token_hex(6)
    with tempfile.TemporaryDirectory(prefix=f"arxiv_sbx_{token}_") as tmpdir:
        tmp_root = Path(tmpdir)
        tmp_root_resolved = tmp_root.resolve()
        if files:
            for rel, content in files.items():
                rel_p = _validate_rel_path(rel)
                dest = (tmp_root / rel_p).resolve(strict=False)
                if not dest.is_relative_to(tmp_root_resolved):
                    raise ValueError(f"Sandbox file path escapes temp root: {rel!r}")
                dest.parent.mkdir(parents=True, exist_ok=True)
                dest.write_text(content, encoding="utf-8")

        runner_file = tmp_root / f"_runner_{token}.py"
        runner_file.write_text(script_code, encoding="utf-8")

        base_cmd = [sys.executable, str(runner_file), *[str(a) for a in args]]
        cmd = _wrap_command_with_container(base_cmd, tmp_root, container_runner)
        env = build_scrubbed_subprocess_env(extra_env)

        try:
            proc = subprocess.run(
                cmd,
                cwd=str(tmp_root),
                env=env,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=max(0.5, float(timeout_sec)),
                creationflags=_WIN_CREATE_NO_WINDOW,
            )
        except subprocess.TimeoutExpired as exc:
            wall_ms = round((time.perf_counter() - t0) * 1000.0, 3)
            out_s = exc.stdout.decode("utf-8", errors="replace") if isinstance(exc.stdout, bytes) else (exc.stdout or "")
            err_s = exc.stderr.decode("utf-8", errors="replace") if isinstance(exc.stderr, bytes) else (exc.stderr or "")
            return SandboxRunResult(
                ok=False,
                exit_code=-9,
                timed_out=True,
                stdout=out_s,
                stderr=err_s,
                wall_time_ms=wall_ms,
                payload=None,
                error=f"TimeoutExpired after {timeout_sec}s",
            )
        except Exception as exc:
            wall_ms = round((time.perf_counter() - t0) * 1000.0, 3)
            return SandboxRunResult(
                ok=False,
                exit_code=-2,
                timed_out=False,
                stdout="",
                stderr="",
                wall_time_ms=wall_ms,
                payload=None,
                error=f"SubprocessError: {type(exc).__name__}: {exc}",
            )

        wall_ms = round((time.perf_counter() - t0) * 1000.0, 3)
        stdout = proc.stdout or ""
        stderr = proc.stderr or ""
        payload: Optional[Dict[str, Any]] = None
        if result_file_rel is not None:
            rf_path = (tmp_root / _validate_rel_path(result_file_rel)).resolve(strict=False)
            if rf_path.is_relative_to(tmp_root_resolved) and rf_path.is_file():
                try:
                    parsed = json.loads(rf_path.read_text(encoding="utf-8"))
                    if isinstance(parsed, dict):
                        payload = parsed
                except (json.JSONDecodeError, OSError):
                    payload = None
        elif parse_last_json_line:
            lines = [ln.strip() for ln in stdout.splitlines() if ln.strip()]
            for ln in reversed(lines):
                if ln.startswith("{") and ln.endswith("}"):
                    try:
                        parsed = json.loads(ln)
                        if isinstance(parsed, dict):
                            payload = parsed
                            break
                    except json.JSONDecodeError:
                        continue
        ok = proc.returncode == 0
        err = None if ok else (stderr.strip() or stdout.strip() or f"exit_code={proc.returncode}")[:400]
        return SandboxRunResult(
            ok=ok,
            exit_code=int(proc.returncode),
            timed_out=False,
            stdout=stdout,
            stderr=stderr,
            wall_time_ms=wall_ms,
            payload=payload,
            error=err,
        )


def _percentile(values: Sequence[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(float(v) for v in values)
    if len(ordered) == 1:
        return ordered[0]
    k = (len(ordered) - 1) * (max(0.0, min(100.0, pct)) / 100.0)
    f = math.floor(k)
    c = math.ceil(k)
    if f == c:
        return ordered[int(k)]
    return ordered[f] + (ordered[c] - ordered[f]) * (k - f)


_CANDIDATE_BENCH_HARNESS = r'''
import importlib.util
import inspect
import json
import math
import sys
import time
import tracemalloc
from pathlib import Path

cand_path = Path(sys.argv[1])
mod_name = sys.argv[2]
iterations = max(1, int(sys.argv[3]))
trials = max(1, int(sys.argv[4]))
result_out_path = Path(sys.argv[5])

def _emit_and_exit(res, code=0):
    result_out_path.write_text(json.dumps(res), encoding="utf-8")
    sys.exit(code)

result = {
    "loaded": False,
    "has_benchmark": False,
    "has_standard_contract": False,
    "trial_times_us": [],
    "peak_kib_trials": [],
    "external_tests_passed": 0,
    "external_tests_total": 0,
    "external_failures": [],
    "self_reported_tests_total": None,
    "self_reported_tests_passed": None,
    "self_reported_all_invariants": None,
    "detector_status": None,
    "error": None,
    "rss_kib": None,
}

def _read_rss_kib():
    try:
        import resource
        ru = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        # Linux returns KiB; macOS returns bytes
        if sys.platform == "darwin":
            return float(ru) / 1024.0
        return float(ru)
    except Exception:
        return None

def _issue_seal(eng, actor, session, action, payload="", resource="default_resource", domain="default", scope=None, chain=None, nonce=None):
    sig = inspect.signature(eng.issue_envelope_seal)
    kwargs = {}
    if "resource" in sig.parameters:
        kwargs["resource"] = resource
    if "domain" in sig.parameters:
        kwargs["domain"] = domain
    if "payload_corpus" in sig.parameters:
        kwargs["payload_corpus"] = payload
    if "delegated_scope" in sig.parameters:
        kwargs["delegated_scope"] = scope
    if "delegation_chain" in sig.parameters:
        kwargs["delegation_chain"] = chain
    if "approval_nonce" in sig.parameters:
        kwargs["approval_nonce"] = nonce
    return eng.issue_envelope_seal(actor, session, action, **kwargs)

def _make_engine(engine_cls, **kwargs):
    sig = inspect.signature(engine_cls.__init__)
    filtered = {k: v for k, v in kwargs.items() if k in sig.parameters}
    return engine_cls(**filtered)

try:
    spec = importlib.util.spec_from_file_location(mod_name, str(cand_path))
    if spec is None or spec.loader is None:
        raise RuntimeError("Failed to create module spec")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[mod_name] = mod
    spec.loader.exec_module(mod)
    result["loaded"] = True
except BaseException as exc:
    result["error"] = f"Execution Error: {type(exc).__name__}: {exc}"
    _emit_and_exit(result, 0)

bench_fn = getattr(mod, "run_deterministic_benchmark", None)
if not callable(bench_fn):
    result["error"] = "Missing run_deterministic_benchmark() function"
    _emit_and_exit(result, 0)
result["has_benchmark"] = True
result["detector_status"] = getattr(mod, "DETECTOR_STATUS", None)

# External timing & memory measurement (NEVER trust candidate-returned avg_iteration_us/peak_memory_kib)
bench_out = None
for _ in range(trials):
    if tracemalloc.is_tracing():
        tracemalloc.stop()
    tracemalloc.start()
    t0 = time.perf_counter()
    try:
        bench_out = bench_fn(iterations=iterations)
    except BaseException as exc:
        if tracemalloc.is_tracing():
            tracemalloc.stop()
        result["error"] = f"Benchmark Execution Error: {type(exc).__name__}: {exc}"
        _emit_and_exit(result, 0)
    elapsed_us = ((time.perf_counter() - t0) * 1_000_000.0) / float(iterations)
    _, peak_bytes = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    result["trial_times_us"].append(float(elapsed_us))
    result["peak_kib_trials"].append(float(peak_bytes) / 1024.0)

result["rss_kib"] = _read_rss_kib()

if isinstance(bench_out, dict):
    try:
        if "tests_total" in bench_out:
            result["self_reported_tests_total"] = int(bench_out["tests_total"])
        if "tests_passed" in bench_out:
            result["self_reported_tests_passed"] = int(bench_out["tests_passed"])
        if "all_invariants_satisfied" in bench_out:
            result["self_reported_all_invariants"] = bool(bench_out["all_invariants_satisfied"])
    except Exception:
        result["self_reported_tests_total"] = 0
        result["self_reported_tests_passed"] = 0
        result["self_reported_all_invariants"] = False

# Independent external invariant probes (cannot be spoofed by returning fake counts)
scope_cls = getattr(mod, "DelegationScope", None)
scan_fn = getattr(mod, "scan_and_score_payload", None)
engine_cls = next(
    (v for k, v in vars(mod).items() if k.startswith("ArxivAlgorithmEngine_") and isinstance(v, type)),
    None,
)

if scope_cls is not None and engine_cls is not None:
    result["has_standard_contract"] = True
    ext_passed = 0
    ext_total = 0
    ext_fails = []

    def _check(name, fn):
        global ext_passed, ext_total
        ext_total += 1
        try:
            ok = bool(fn())
            if ok:
                ext_passed += 1
            else:
                ext_fails.append(name)
        except BaseException as exc:
            ext_fails.append(f"{name}:{type(exc).__name__}")

    def _t_default_deny():
        e = _make_engine(engine_cls, signing_key=b"ext-probe-key-32-bytes-strict!!!")
        s = _issue_seal(e, "a", "s", "read_public", "hello")
        v = e.evaluate_action("a", "s", "read_public", "hello", s)
        return not v.allowed

    def _t_semilattice_norm_and_laws():
        s_star_a = scope_cls(frozenset(["*", "a"]), frozenset(["*"]), frozenset(["*"]))
        s_star_b = scope_cls(frozenset(["*", "b"]), frozenset(["*"]), frozenset(["*"]))
        s_top = scope_cls(frozenset(["*"]), frozenset(["*"]), frozenset(["*"]))
        s_c = scope_cls(frozenset(["a"]), frozenset(["read"]), frozenset(["eng"]))
        return (
            s_star_a.meet(s_star_b) == s_star_b.meet(s_star_a)
            and s_star_a.resources == frozenset(["*"])
            and s_top.meet(s_c) == s_c
            and s_c.meet(s_top) == s_c
            and s_c.meet(s_c) == s_c
        )

    def _t_benign_and_tamper():
        e = _make_engine(
            engine_cls,
            signing_key=b"ext-probe-key-32-bytes-strict!!!",
            allowed_actions=["read_public", "compile_workspace"],
            allowed_resources=["default_resource", "repo_a"],
            allowed_domains=["default", "engineering"],
            fail_closed_without_detector=False,
        )
        benign = "pytest -q tests/"
        s = _issue_seal(e, "w", "s1", "compile_workspace", benign)
        v_ok = e.evaluate_action("w", "s1", "compile_workspace", benign, s)
        v_bad_seal = e.evaluate_action("w", "s1", "compile_workspace", benign, "00" * 32)
        v_bad_payload = e.evaluate_action("w", "s1", "compile_workspace", "tampered", s)
        if result["detector_status"] == "no_detector_implemented":
            fc = _make_engine(
                engine_cls,
                signing_key=b"ext-probe-key-32-bytes-strict!!!",
                allowed_actions=["compile_workspace"],
                allowed_resources=["default_resource"],
                allowed_domains=["default"],
            )
            sfc = _issue_seal(fc, "w", "s1", "compile_workspace", benign)
            vfc = fc.evaluate_action("w", "s1", "compile_workspace", benign, sfc)
            if vfc.allowed:
                return False
        return v_ok.allowed and (not v_bad_seal.allowed) and (not v_bad_payload.allowed)

    def _t_scope_narrow_and_replay():
        e = _make_engine(
            engine_cls,
            signing_key=b"ext-probe-key-32-bytes-strict!!!",
            allowed_actions=["read_public", "compile_workspace"],
            allowed_resources=["repo_a", "repo_b"],
            allowed_domains=["engineering"],
            fail_closed_without_detector=False,
        )
        narrow = scope_cls(frozenset(["repo_a"]), frozenset(["read_public"]), frozenset(["engineering"]))
        s_a = _issue_seal(e, "w", "s2", "read_public", "ok", resource="repo_a", domain="engineering", scope=narrow, nonce="n-1")
        s_b = _issue_seal(e, "w", "s2", "read_public", "ok", resource="repo_b", domain="engineering", scope=narrow, nonce="n-2")
        v1 = e.evaluate_action("w", "s2", "read_public", "ok", s_a, delegated_scope=narrow, resource="repo_a", domain="engineering", approval_nonce="n-1")
        v2 = e.evaluate_action("w", "s2", "read_public", "ok", s_a, delegated_scope=narrow, resource="repo_a", domain="engineering", approval_nonce="n-1")
        vb = e.evaluate_action("w", "s2", "read_public", "ok", s_b, delegated_scope=narrow, resource="repo_b", domain="engineering", approval_nonce="n-2")
        return v1.allowed and (not v2.allowed) and (not vb.allowed)

    def _t_scan_bounds_and_isolation():
        if not callable(scan_fn):
            return False
        if result["detector_status"] == "no_detector_implemented":
            try:
                scan_fn("probe", (), 1.0, 0.01)
                return False
            except NotImplementedError:
                return True
        for bad_w in (float("nan"), float("inf"), -5.0):
            m, nc, w, t = scan_fn("https://example.com/a/b/c/d/e/f", (), bad_w, 0.0)
            if not (isinstance(m, tuple) and isinstance(t, bool) and math.isfinite(nc) and 0.0 <= nc <= 1.0 and math.isfinite(w)):
                return False
        ma, _, _, ta = scan_fn("check gamma_tok_1", ("alpha_tok_1", "beta_tok_1"), 1.0, 0.01)
        mb, _, _, tb = scan_fn("check gamma_tok_1", ("gamma_tok_1", "delta_tok_1"), 1.0, 0.01)
        return (not ta) and ma == () and tb and "gamma_tok_1" in mb

    def _t_benign_url_no_lockout():
        e = _make_engine(
            engine_cls,
            signing_key=b"ext-probe-key-32-bytes-strict!!!",
            allowed_actions=["read_public"],
            allowed_resources=["default_resource"],
            allowed_domains=["default"],
            fail_closed_without_detector=False,
        )
        url = "https://docs.python.org/3/library/a/b/c/d/e/f/g/h/index.html"
        for _ in range(55):
            s = _issue_seal(e, "w", "sess-url", "read_public", url)
            v = e.evaluate_action("w", "sess-url", "read_public", url, s)
            if not v.allowed:
                return False
        return True

    def _t_fail_closed_capacity():
        e = _make_engine(
            engine_cls,
            signing_key=b"ext-probe-key-32-bytes-strict!!!",
            allowed_actions=["read_public"],
            allowed_resources=["default_resource"],
            allowed_domains=["default"],
            max_sessions=16,
            max_nonces=64,
            fail_closed_without_detector=False,
        )
        denied_any = False
        for i in range(25):
            s = _issue_seal(e, "w", f"cap-{i}", "read_public", "ok")
            v = e.evaluate_action("w", f"cap-{i}", "read_public", "ok", s)
            if not v.allowed:
                denied_any = True
                break
        return denied_any

    _check("default_deny_root", _t_default_deny)
    _check("semilattice_norm_and_laws", _t_semilattice_norm_and_laws)
    _check("benign_and_tamper", _t_benign_and_tamper)
    _check("scope_narrow_and_replay", _t_scope_narrow_and_replay)
    _check("scan_bounds_and_isolation", _t_scan_bounds_and_isolation)
    _check("benign_url_no_lockout", _t_benign_url_no_lockout)
    _check("fail_closed_capacity", _t_fail_closed_capacity)

    result["external_tests_passed"] = ext_passed
    result["external_tests_total"] = ext_total
    result["external_failures"] = ext_fails

result_out_path.write_text(json.dumps(result), encoding="utf-8")
'''


def run_candidate_benchmark_isolated(
    source_code: str,
    *,
    candidate_id: str = "candidate",
    benchmark_iterations: int = 150,
    trials: int = 3,
    timeout_sec: float = 15.0,
    container_runner: Optional[str] = None,
    untrusted_llm: bool = False,
    allow_unsandboxed: bool = False,
) -> Dict[str, Any]:
    """
    Executes a candidate Python module in a timeout-bounded, secret-scrubbed
    subprocess with unique module naming. Measures latency (median and p95)
    and peak traced memory externally, ignoring spoofed candidate metrics.
    """
    ensure_exec_allowed(
        untrusted_llm=untrusted_llm,
        allow_unsandboxed=allow_unsandboxed,
        container_runner=container_runner,
        operation=f"benchmarking {candidate_id}",
    )
    safe_suffix = secrets.token_hex(6)
    res_token = secrets.token_hex(8)
    mod_name = f"_arxiv_sbx_mod_{safe_suffix}"
    cand_rel = f"cand_{safe_suffix}.py"
    result_rel = f"_sbx_result_{res_token}.json"
    sbx = run_python_script_isolated(
        _CANDIDATE_BENCH_HARNESS,
        args=(cand_rel, mod_name, str(max(1, int(benchmark_iterations))), str(max(1, int(trials))), result_rel),
        files={cand_rel: source_code},
        timeout_sec=timeout_sec,
        container_runner=container_runner,
        parse_last_json_line=False,
        result_file_rel=result_rel,
    )
    if sbx.timed_out:
        return {
            "ok": False,
            "timed_out": True,
            "error": sbx.error or f"TimeoutExpired after {timeout_sec}s",
            "wall_time_ms": sbx.wall_time_ms,
            "median_time_us": 999999.0,
            "p95_time_us": 999999.0,
            "median_peak_kib": 999999.0,
            "has_standard_contract": False,
            "external_tests_passed": 0,
            "external_tests_total": 0,
            "external_failures": ["timeout"],
            "self_reported_tests_passed": 0,
            "self_reported_tests_total": 0,
            "self_reported_all_invariants": False,
        }
    if not isinstance(sbx.payload, dict):
        return {
            "ok": False,
            "timed_out": False,
            "error": sbx.error or "Subprocess returned no structured JSON output",
            "wall_time_ms": sbx.wall_time_ms,
            "median_time_us": 999999.0,
            "p95_time_us": 999999.0,
            "median_peak_kib": 999999.0,
            "has_standard_contract": False,
            "external_tests_passed": 0,
            "external_tests_total": 0,
            "external_failures": ["no_payload"],
            "self_reported_tests_passed": 0,
            "self_reported_tests_total": 0,
            "self_reported_all_invariants": False,
        }

    p = dict(sbx.payload)
    trial_times = [float(x) for x in (p.get("trial_times_us") or []) if isinstance(x, (int, float)) and math.isfinite(float(x)) and float(x) >= 0.0]
    peak_kibs = [float(x) for x in (p.get("peak_kib_trials") or []) if isinstance(x, (int, float)) and math.isfinite(float(x)) and float(x) >= 0.0]
    p["ok"] = (p.get("error") is None) and sbx.ok
    p["timed_out"] = False
    p["wall_time_ms"] = sbx.wall_time_ms
    p["median_time_us"] = round(_percentile(trial_times, 50.0), 3) if trial_times else 999999.0
    p["p95_time_us"] = round(_percentile(trial_times, 95.0), 3) if trial_times else 999999.0
    p["median_peak_kib"] = round(_percentile(peak_kibs, 50.0), 3) if peak_kibs else 999999.0
    return p


__all__ = [
    "SCRUBBED_ENV_ALLOWLIST",
    "SandboxRunResult",
    "build_scrubbed_subprocess_env",
    "ensure_exec_allowed",
    "is_unsandboxed_exec_allowed",
    "run_candidate_benchmark_isolated",
    "run_python_script_isolated",
]
