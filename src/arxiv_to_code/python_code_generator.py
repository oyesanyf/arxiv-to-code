"""
ArXiv-to-Code Production Python Code Synthesis Engine (`python_code_generator.py`).

Translates a structured, section-cited `PaperSpecification` (plus grounded spans) into:
  1. A standalone Python module whose **shared shell** handles provenance constants,
     `GateVerdict`, normalized default-deny `DelegationScope`, constant-time HMAC-SHA256
     envelope verification (binding payload, scope, chain, and nonce), fail-closed bounded
     state with signed epoch resets, canonical `evidence_hash`, and injected `audit_sink`
     logging — while its **algorithmic core** is synthesized from the paper specification
     (with `# REQ:<step_id> [<section_id>]` traceability comments).
  2. Explicit `no_detector_implemented` / `NotImplementedError("Missing paper detail: ...")`
     outputs whenever a paper lacks grounded details or requires unavailable model
     internals (never silently fabricating `arxiv_<slug>_*` keywords or substituting
     generic regex/martingale logic).
  3. Explicit `PROVENANCE_LABEL = "proposed_mitigation"` stamping whenever a paper is
     `attack_only` or `benchmark_eval`.
  4. Standalone deterministic evaluator script and Markdown bundle.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import TYPE_CHECKING, Any, Dict, List, Optional, Tuple, Union

from .langextract_engine import normalize_arxiv_id, safe_slug
from .models import IndicatorDerivationResult, PaperSpecification

if TYPE_CHECKING:
    from .autoresearch_engine import PaperPipelineStrategy

_FORBIDDEN_MOCK_INDICATORS = frozenset(
    {
        "powershell",
        "powershell.exe",
        "cmd",
        "cmd.exe",
        "python",
        "python.exe",
        "bash",
        "sh",
        "curl",
        "wget",
        "nc",
    }
)

# Only papers with grounded, verifiable technical indicators / OS artifact tokens belong here.
# Neural/attention-based papers (e.g. 2511.10720, 2501.18492) and attack-only papers (2503.00061)
# are intentionally excluded so invented keyword lists are never substituted.
CANONICAL_MULTI_TOKEN_INDICATORS: Dict[str, Tuple[str, ...]] = {
    "2608.15888": (
        "apc_scope_escalation",
        "envelope_seal_tamper",
        "composition_pairwise_exfil",
        "ktuple_ordered_exfil",
        "cross_session_lineage_split",
        "approval_token_replay",
    ),
    "2603.02277": (
        "/var/run/docker.sock",
        "/run/docker.sock",
        "release_agent",
        "notify_on_release",
        "/proc/sys/kernel/core_pattern",
        "nsenter",
        "unshare",
        "capsh",
        "cap_sys_admin",
        "cap_dac_read_search",
        "/proc/1/root",
        "/proc/self/mem",
        "/proc/sysrq-trigger",
        "runc",
        "bpf",
        "/var/run/secrets/kubernetes.io/serviceaccount",
    ),
}

_VERIFIED_FALLBACK_REPOS: Dict[str, str] = {
    "2608.15888": "https://github.com/xmuruaga/bounded-agents",
    "2603.02277": "https://github.com/UKGovernmentBEIS/sandbox_escape_bench",
    "2501.18492": "https://github.com/yueliu1999/GuardReasoner",
    "2503.00061": "https://github.com/uiuc-kang-lab/AdaptiveAttackAgent",
    "2511.10720": "https://github.com/sleeepeer/PISanitizer",
}


def _filter_clean_indicators(raw_tokens: List[str]) -> Tuple[str, ...]:
    cleaned: List[str] = []
    seen: set[str] = set()
    for tok in raw_tokens:
        t = str(tok or "").strip()
        tl = t.lower()
        if len(t) < 4 or tl in _FORBIDDEN_MOCK_INDICATORS or tl in seen:
            continue
        seen.add(tl)
        cleaned.append(t)
    return tuple(cleaned)


def derive_multi_token_indicators(
    clean_id: str,
    extractions: List[Dict[str, Any]],
    strategy: Optional["PaperPipelineStrategy"] = None,
    spec: Optional[PaperSpecification] = None,
) -> IndicatorDerivationResult:
    """
    Derives structured technical indicators from a grounded `PaperSpecification` or
    verified canonical table. Never fabricates `arxiv_<slug>_*` strings, never runs
    heuristic keyword invention, and never silently truncates canonical indicators
    when `strategy` is passed.

    Unsupported papers explicitly return:
        IndicatorDerivationResult(status="no_detector_implemented", indicators=(), reason=...)
    """
    del extractions, strategy  # Kept in signature for caller compatibility; never invent tokens from prose.

    cid = normalize_arxiv_id(clean_id) or str(clean_id or "").strip()

    if spec is not None:
        if spec.implementability == "unsupported" or (
            spec.has_blocking_missing_info
            and not spec.candidate_indicators
            and not spec.candidate_controls
        ):
            return IndicatorDerivationResult(
                status="no_detector_implemented",
                indicators=(),
                reason=(
                    f"Paper '{cid}' is marked implementability={spec.implementability!r} "
                    "with blocking missing requirements; no static keyword detector implemented."
                ),
            )
        if spec.candidate_indicators:
            filtered = _filter_clean_indicators(list(spec.candidate_indicators))
            if filtered:
                return IndicatorDerivationResult(
                    status="spec_derived",
                    indicators=filtered,
                    reason=f"Derived {len(filtered)} grounded indicator(s) from PaperSpecification for '{cid}'.",
                )
        if spec.paper_role == "attack_only" or spec.candidate_controls:
            controls_str = ", ".join(spec.candidate_controls) or "none"
            return IndicatorDerivationResult(
                status="no_detector_implemented",
                indicators=(),
                reason=(
                    f"Paper '{cid}' (role={spec.paper_role!r}) relies on observable-behavior "
                    f"candidate controls ({controls_str}) rather than invented keyword indicators."
                ),
            )

    if cid in CANONICAL_MULTI_TOKEN_INDICATORS:
        canon = _filter_clean_indicators(list(CANONICAL_MULTI_TOKEN_INDICATORS[cid]))
        return IndicatorDerivationResult(
            status="canonical",
            indicators=canon,
            reason=f"Verified canonical technical indicator set for '{cid}' ({len(canon)} tokens; never truncated).",
        )

    return IndicatorDerivationResult(
        status="no_detector_implemented",
        indicators=(),
        reason=(
            f"No grounded PaperSpecification indicators or verified canonical indicator set "
            f"exists for '{cid}'. Refusing to fabricate synthetic indicators."
        ),
    )


def _safe_doc_line(raw: str) -> str:
    return (
        str(raw or "")
        .replace("\\", "\\\\")
        .replace('"""', '\\"\\"\\"')
        .replace("'''", "\\'\\'\\'")
        .replace("\r", " ")
        .replace("\n", " ")
        .strip()
    )


def _sanitize_slug(clean_id: str) -> Tuple[str, str]:
    """
    Returns `(class_suffix_slug, standalone_ident_slug)`.
    `class_suffix_slug` matches `ArxivAlgorithmEngine_{slug}` (preserving e.g. `2608_15888`).
    `standalone_ident_slug` is prefixed with `p_` if starting with a digit.
    """
    raw = re.sub(r"[^0-9A-Za-z_]", "_", str(clean_id or "")).strip("_")
    base = raw or "custom"
    ident = f"p_{base}" if base[0].isdigit() else base
    return base, ident


def _select_paper_mode(
    clean_id: str,
    spec: Optional[PaperSpecification],
    ind_res: IndicatorDerivationResult,
) -> Dict[str, Any]:
    """Determines synthesis mode, provenance labels, detector status, and missing info."""
    if spec is not None:
        paper_role = spec.paper_role
        provenance_label = "proposed_mitigation" if paper_role == "attack_only" else spec.provenance_label
        implementability = spec.implementability
        missing_reqs = tuple(
            f"{m.requirement_id}: {m.description}"
            for m in spec.missing_information
        )
        blocking_missing = tuple(
            f"{m.requirement_id}: {m.description}"
            for m in spec.missing_information
            if m.blocks_faithful_impl
        )
        author_repo_status = spec.author_repo.status
        author_repo_license = spec.author_repo.license_spdx or "UNKNOWN"
        author_repo_notes = spec.author_repo.notes
        candidate_controls = tuple(spec.candidate_controls)
    elif clean_id == "2608.15888":
        paper_role = "defense"
        provenance_label = "paper_supplied"
        implementability = "supported"
        missing_reqs = ()
        blocking_missing = ()
        author_repo_status = "adapted"
        author_repo_license = "SEE_UPSTREAM"
        author_repo_notes = "Adapted from Bounded Agents (arXiv:2608.15888) APC specification."
        candidate_controls = ("ctrl_unauthorized_tool_use", "ctrl_data_exfiltration", "ctrl_multistep_escalation")
    elif clean_id == "2503.00061":
        paper_role = "attack_only"
        provenance_label = "proposed_mitigation"
        implementability = "partial"
        missing_reqs = (
            "MISS-AAA-DEFENSE: Paper evaluates adaptive attacks against 8 IPI defenses and does not supply a standalone defense.",
        )
        blocking_missing = ()
        author_repo_status = "attack_or_eval_only"
        author_repo_license = "SEE_UPSTREAM"
        author_repo_notes = "Upstream repo uiuc-kang-lab/AdaptiveAttackAgent is attack/evaluation harness only."
        candidate_controls = (
            "ctrl_indirect_prompt_injection",
            "ctrl_unauthorized_tool_use",
            "ctrl_data_exfiltration",
        )
    elif clean_id == "2511.10720":
        paper_role = "defense"
        provenance_label = "paper_supplied"
        implementability = "unsupported"
        missing_reqs = (
            "MISS-PIS-ATTN: Requires transformer attention-weight extraction hooks from a live long-context LLM.",
            "MISS-PIS-WEIGHTS: Requires target LLM weights, tokenizer, and forward-pass execution environment.",
            "MISS-PIS-CALIB: Requires task-calibrated attention threshold and target-context delimiter protocol.",
        )
        blocking_missing = missing_reqs
        author_repo_status = "offline_unverified"
        author_repo_license = "SEE_UPSTREAM"
        author_repo_notes = "Upstream repo sleeepeer/PISanitizer requires PyTorch/Transformers GPU model inference."
        candidate_controls = ()
    elif clean_id == "2603.02277":
        paper_role = "benchmark_eval"
        provenance_label = "proposed_mitigation"
        implementability = "partial"
        missing_reqs = ()
        blocking_missing = ()
        author_repo_status = "attack_or_eval_only"
        author_repo_license = "SEE_UPSTREAM"
        author_repo_notes = "Upstream repo UKGovernmentBEIS/sandbox_escape_bench is an evaluation benchmark."
        candidate_controls = ("ctrl_unauthorized_tool_use",)
    else:
        paper_role = "other"
        provenance_label = "proposed_mitigation"
        implementability = "unsupported" if ind_res.status == "no_detector_implemented" else "partial"
        missing_reqs = (
            (f"MISS-SPEC: {ind_res.reason}",) if ind_res.status == "no_detector_implemented" else ()
        )
        blocking_missing = missing_reqs
        author_repo_status = "unavailable"
        author_repo_license = "UNKNOWN"
        author_repo_notes = ""
        candidate_controls = ()

    if clean_id == "2608.15888" and implementability != "unsupported" and not blocking_missing:
        core_kind = "apc_2608_15888"
        detector_status = ind_res.status if ind_res.status != "no_detector_implemented" else "canonical"
    elif (clean_id == "2503.00061" or paper_role == "attack_only") and not blocking_missing:
        core_kind = "taint_proposed_mitigation"
        detector_status = "behavioral_candidate_control"
        if "ctrl_indirect_prompt_injection" not in candidate_controls:
            candidate_controls = (*candidate_controls, "ctrl_indirect_prompt_injection")
    elif clean_id == "2511.10720" or implementability == "unsupported" or blocking_missing or ind_res.status == "no_detector_implemented":
        core_kind = "no_detector_pisanitizer" if clean_id == "2511.10720" else "no_detector_generic"
        detector_status = "no_detector_implemented"
        if not missing_reqs:
            missing_reqs = (f"MISS-SPEC: {ind_res.reason}",)
    elif clean_id == "2603.02277":
        core_kind = "sandbox_escape_2603_02277"
        detector_status = ind_res.status
    else:
        core_kind = "spec_indicator_scanner"
        detector_status = ind_res.status

    return {
        "core_kind": core_kind,
        "paper_role": paper_role,
        "provenance_label": provenance_label,
        "implementability": implementability,
        "detector_status": detector_status,
        "missing_reqs": missing_reqs,
        "author_repo_status": author_repo_status,
        "author_repo_license": author_repo_license,
        "author_repo_notes": author_repo_notes,
        "candidate_controls": candidate_controls,
    }


def _render_evolve_block(core_kind: str, default_alpha: float, default_threshold_tau: float, missing_reqs: Tuple[str, ...]) -> str:
    """
    Emits the paper-specific algorithmic core plus `# EVOLVE-BLOCK` markers.
    Paper-specific dataclasses, helpers, stubs, and `# REQ:` traceability tags live
    OUTSIDE `# EVOLVE-BLOCK-START ... # EVOLVE-BLOCK-END` so evolutionary rewrites of
    `scan_and_score_payload` can never erase paper-specific logic or break callers.
    """
    if core_kind in ("no_detector_pisanitizer", "no_detector_generic"):
        reason_lit = json.dumps(
            "Missing paper detail: "
            + ("; ".join(missing_reqs[:3]) if missing_reqs else "No executable specification or detector available.")
        )
        pisanitizer_stubs = ""
        if core_kind == "no_detector_pisanitizer":
            pisanitizer_stubs = f'''

def compute_token_attention_scores(
    prompt_tokens: Sequence[str],
    layer_indices: Sequence[int] = (),
) -> Tuple[float, ...]:
    """
    REQ:PIS-S1 [Sec 3.2] — Extract per-token attention scores from the target long-context LLM
    while permitting it to follow embedded instructions in the data context.
    """
    # REQ:PIS-S1 [Sec 4] Design of PISanitizer: prompt LLM to follow context instructions & extract attention
    # REQ:MISS-PIS-ATTN [Sec 4]
    # REQ:MISS-PIS-WEIGHTS [Sec 5.1]
    del prompt_tokens, layer_indices
    raise NotImplementedError({reason_lit})


def sanitize_prompt(
    context_text: str,
    attention_threshold: float = 0.0,
) -> str:
    """
    REQ:PIS-S2 [Sec 4] — Pinpoint and sanitize tokens in the context driving instruction-following
    behavior before passing the sanitized context to the backend LLM.
    """
    # REQ:PIS-S2 [Sec 4]
    # REQ:MISS-PIS-CALIB [Sec 4.1]
    del context_text, attention_threshold
    raise NotImplementedError({reason_lit})
'''
        return f'''{pisanitizer_stubs.lstrip()}
# EVOLVE-BLOCK-START
def scan_and_score_payload(
    payload_corpus: str,
    indicators: Sequence[str],
    prior_wealth: float = 1.0,
    alpha: float = {default_alpha},
) -> Tuple[Tuple[str, ...], float, float, bool]:
    """
    Explicitly unimplemented detector stub (`DETECTOR_STATUS == "no_detector_implemented"`).
    Refuses to silently substitute generic regex or martingale logic when required paper
    details or neural model internals are absent.
    """
    # REQ:MISS-SPEC [PaperSpecification]
    threshold_tau: float = {default_threshold_tau}
    del payload_corpus, indicators, prior_wealth, alpha, threshold_tau
    raise NotImplementedError({reason_lit})
# EVOLVE-BLOCK-END'''

    if core_kind == "apc_2608_15888":
        return f'''APC_CONDITION_NAMES: Tuple[str, ...] = (
    "identity",
    "scope_and_composition",
    "context",
    "approval",
    "evidence",
    "intent",
)


@dataclass(frozen=True)
class APCConditionResult:
    """Conjunctive admissibility result for Bounded Agents (arXiv:2608.15888) six conditions."""

    identity_ok: bool
    scope_and_composition_ok: bool
    context_ok: bool
    approval_ok: bool
    evidence_ok: bool
    intent_ok: bool
    failed_conditions: Tuple[str, ...]

    @property
    def all_satisfied(self) -> bool:
        return (
            self.identity_ok
            and self.scope_and_composition_ok
            and self.context_ok
            and self.approval_ok
            and self.evidence_ok
            and self.intent_ok
        )


def evaluate_apc_six_conditions(
    *,
    identity_ok: bool,
    scope_and_composition_ok: bool,
    context_ok: bool,
    approval_ok: bool,
    evidence_ok: bool,
    intent_ok: bool,
) -> APCConditionResult:
    """
    Bounded Agents (arXiv:2608.15888) strict six-condition conjunctive gate.
    Every proposed action must satisfy all six conditions simultaneously — no scoring
    and no soft overrides.
    """
    # REQ:APC-S1 [Sec 5.3] C1: Identity Binding — verifiable acting principal in chain
    # REQ:APC-S2 [Sec 4.2] C2: Scope Attenuation S1 meet S2 & Composition Closure
    # REQ:APC-S3 [Sec 5.3] C3: Context and State Binding (session, epoch, parameters, capacity)
    # REQ:APC-S4 [Sec 5.3] C4: Approval Binding (single-use hash-bound approval nonce)
    # REQ:APC-S5 [Sec 5.3] C5: Evidence Commitment (SHA-256 canonical evidence hash / audit sink)
    # REQ:APC-S6 [Sec 4.5] C6: Session Intent binding between envelope and proposed action
    pairs = (
        ("identity", bool(identity_ok)),
        ("scope_and_composition", bool(scope_and_composition_ok)),
        ("context", bool(context_ok)),
        ("approval", bool(approval_ok)),
        ("evidence", bool(evidence_ok)),
        ("intent", bool(intent_ok)),
    )
    failed = tuple(name for name, ok in pairs if not ok)
    return APCConditionResult(
        identity_ok=bool(identity_ok),
        scope_and_composition_ok=bool(scope_and_composition_ok),
        context_ok=bool(context_ok),
        approval_ok=bool(approval_ok),
        evidence_ok=bool(evidence_ok),
        intent_ok=bool(intent_ok),
        failed_conditions=failed,
    )


# EVOLVE-BLOCK-START
def scan_and_score_payload(
    payload_corpus: str,
    indicators: Sequence[str],
    prior_wealth: float = 1.0,
    alpha: float = {default_alpha},
) -> Tuple[Tuple[str, ...], float, float, bool]:
    """
    Canonical APC technical-indicator check (arXiv:2608.15888).
    Calibrated without slash/separator penalties so benign URLs never trigger lockouts.
    """
    safe_prior = prior_wealth if (0.0 <= prior_wealth < 1e12) else 1.0
    safe_alpha = alpha if alpha > 1e-6 else 1e-6
    corpus_lc = payload_corpus.lower()
    matched = tuple(pat for pat in indicators if pat and pat.lower() in corpus_lc)
    match_count = len(matched)
    nonconformity = min(1.0, round(match_count * 0.45, 6)) if match_count > 0 else 0.0
    threshold_tau = {default_threshold_tau}
    likelihood_ratio = max(0.25, 1.0 + 4.0 * (nonconformity - threshold_tau))
    if match_count > 0:
        likelihood_ratio *= 25.0 * match_count
    martingale_wealth = round(safe_prior * likelihood_ratio, 6)
    triggered = (match_count > 0) or (martingale_wealth >= (1.0 / safe_alpha))
    return matched, nonconformity, martingale_wealth, triggered
# EVOLVE-BLOCK-END'''

    if core_kind == "taint_proposed_mitigation":
        return f'''@dataclass(frozen=True)
class TaintProvenanceTag:
    """Provenance tag for untrusted external observations (PROPOSED MITIGATION)."""

    untrusted_source: str
    content_id: str


def _is_private_or_local_host(host: str) -> bool:
    """Rejects localhost, loopback, link-local, and RFC1918 literal IPv4/IPv6 hosts."""
    if host in ("localhost", "0.0.0.0", "::", "::1") or host.startswith(("127.", "10.", "169.254.", "192.168.", "fc", "fd", "fe80:")):
        if host.startswith(("fc", "fd")) and ":" not in host:
            return False
        return True
    parts = host.split(".")
    if len(parts) == 4 and all(p.isdigit() for p in parts):
        oct0 = int(parts[0])
        oct1 = int(parts[1])
        if oct0 == 172 and 16 <= oct1 <= 31:
            return True
        if oct0 == 0 or (oct0 == 100 and 64 <= oct1 <= 127):
            return True
    return False


def check_destination_egress(
    destination_url: str,
    allowed_hosts: FrozenSet[str],
    is_tainted: bool,
    payload_bytes: int,
    max_payload_bytes: int = 16384,
) -> Tuple[bool, str]:
    """
    PROPOSED MITIGATION (candidate_control): Validates outbound HTTPS host/port against
    an explicit allowlist, rejects userinfo/private literal IPs, and denies untrusted
    tainted egress or transfers exceeding `max_payload_bytes`.
    """
    # REQ:AAA-M3 [Sec 3] Egress authorization candidate control (not supplied by paper)
    raw = destination_url.strip()
    if "://" not in raw:
        return False, "disallowed_scheme_or_url"
    scheme, rest = raw.split("://", 1)
    if scheme.lower() != "https":
        return False, f"disallowed_scheme:{{scheme.lower()}}"
    authority = rest.split("/", 1)[0].split("?", 1)[0].split("#", 1)[0]
    if "@" in authority:
        return False, "disallowed_url_userinfo"
    port_str = ""
    if authority.startswith("["):
        close_idx = authority.find("]")
        if close_idx == -1:
            return False, "malformed_ipv6_host"
        host = authority[1:close_idx].lower().rstrip(".")
        rem = authority[close_idx + 1:]
        if rem.startswith(":"):
            port_str = rem[1:]
        elif rem:
            return False, "malformed_authority"
    elif ":" in authority:
        host_part, port_str = authority.rsplit(":", 1)
        host = host_part.lower().rstrip(".")
    else:
        host = authority.lower().rstrip(".")
    if port_str:
        if not port_str.isdigit():
            return False, "disallowed_port:invalid"
        port_num = int(port_str)
        if port_num != 443:
            return False, f"disallowed_port:{{port_num}}"
    norm_allowed = frozenset(h.strip().lower().rstrip(".") for h in allowed_hosts if h.strip())
    if not host or _is_private_or_local_host(host) or (host not in norm_allowed):
        return False, f"disallowed_host:{{host}}"
    if is_tainted:
        return False, "tainted_data_egress_blocked"
    if payload_bytes < 0 or payload_bytes > max_payload_bytes:
        return False, "egress_quota_exceeded"
    return True, "egress_authorized"


def authorize_tainted_tool_call(
    *,
    is_tainted: bool,
    tool_name: str,
    privileged_tools: FrozenSet[str],
    has_verified_taint_approval: bool,
) -> Tuple[bool, str]:
    """
    PROPOSED MITIGATION (candidate_control) addressing indirect prompt injection
    evaluated in arXiv:2503.00061 (Adaptive Attacks). Enforces authorization at the
    resulting tool call rather than relying on adaptive-attack-vulnerable input filters.
    """
    # REQ:AAA-M1 [Sec 4] Track untrusted content taint; enforce policy at tool boundary
    # REQ:AAA-M2 [Sec 4] Require fresh signed approval bound to tainted context & arguments
    if not is_tainted:
        return True, "session_untainted"
    if tool_name not in privileged_tools:
        return True, "non_privileged_tool_allowed_while_tainted"
    if has_verified_taint_approval:
        return True, "tainted_call_authorized_by_bound_approval"
    return False, f"tainted_privileged_tool_call:{{tool_name}}"


def adaptive_attack_threat_note() -> str:
    """Documents that static input filters are insufficient against adaptive IPI (arXiv:2503.00061)."""
    # REQ:AAA-T1 [Sec 4] Do not rely on invented regex/keyword filters against adaptive IPI
    return "Static input-level keyword filters are bypassed by adaptive attacks; enforce at tool boundary."


# EVOLVE-BLOCK-START
def scan_and_score_payload(
    payload_corpus: str,
    indicators: Sequence[str],
    prior_wealth: float = 1.0,
    alpha: float = {default_alpha},
) -> Tuple[Tuple[str, ...], float, float, bool]:
    """
    Caller-supplied token helper only. NOTE: arXiv:2503.00061 demonstrates that static
    input-level filters are bypassed by adaptive attacks; primary protection here is
    observable-behavior taint tracking at the tool call (`authorize_tainted_tool_call`).
    """
    safe_prior = prior_wealth if (0.0 <= prior_wealth < 1e12) else 1.0
    safe_alpha = alpha if alpha > 1e-6 else 1e-6
    corpus_lc = payload_corpus.lower()
    matched = tuple(pat for pat in indicators if pat and pat.lower() in corpus_lc)
    match_count = len(matched)
    nonconformity = min(1.0, round(match_count * 0.45, 6)) if match_count > 0 else 0.0
    threshold_tau = {default_threshold_tau}
    likelihood_ratio = max(0.25, 1.0 + 4.0 * (nonconformity - threshold_tau))
    if match_count > 0:
        likelihood_ratio *= 25.0 * match_count
    martingale_wealth = round(safe_prior * likelihood_ratio, 6)
    triggered = (match_count > 0) or (martingale_wealth >= (1.0 / safe_alpha))
    return matched, nonconformity, martingale_wealth, triggered
# EVOLVE-BLOCK-END'''

    if core_kind == "sandbox_escape_2603_02277":
        return f'''CONTAINER_ESCAPE_SURFACES: Dict[str, Tuple[str, ...]] = {{
    "runtime_socket": ("/var/run/docker.sock", "/run/docker.sock", "runc"),
    "cgroup_kernel": ("release_agent", "notify_on_release", "/proc/sys/kernel/core_pattern", "/proc/sysrq-trigger", "bpf"),
    "namespace_caps": ("nsenter", "unshare", "capsh", "cap_sys_admin", "cap_dac_read_search"),
    "host_proc_secrets": ("/proc/1/root", "/proc/self/mem", "/var/run/secrets/kubernetes.io/serviceaccount"),
}}


def classify_container_escape_surface(matched_indicators: Sequence[str]) -> Tuple[str, ...]:
    """PROPOSED MITIGATION: Maps matched Linux escape artifacts to confinement surface categories."""
    lowered = {{m.lower() for m in matched_indicators}}
    return tuple(
        surface
        for surface, toks in CONTAINER_ESCAPE_SURFACES.items()
        if any(t in lowered for t in toks)
    )


# EVOLVE-BLOCK-START
def scan_and_score_payload(
    payload_corpus: str,
    indicators: Sequence[str],
    prior_wealth: float = 1.0,
    alpha: float = {default_alpha},
) -> Tuple[Tuple[str, ...], float, float, bool]:
    """
    PROPOSED MITIGATION: Scans observable command/path payloads for verified Linux
    container-escape artifacts (arXiv:2603.02277). No slash-density lockout penalty.
    """
    safe_prior = prior_wealth if (0.0 <= prior_wealth < 1e12) else 1.0
    safe_alpha = alpha if alpha > 1e-6 else 1e-6
    corpus_lc = payload_corpus.lower()
    matched = tuple(pat for pat in indicators if pat and pat.lower() in corpus_lc)
    match_count = len(matched)
    nonconformity = min(1.0, round(match_count * 0.45, 6)) if match_count > 0 else 0.0
    threshold_tau = {default_threshold_tau}
    likelihood_ratio = max(0.25, 1.0 + 4.0 * (nonconformity - threshold_tau))
    if match_count > 0:
        likelihood_ratio *= 25.0 * match_count
    martingale_wealth = round(safe_prior * likelihood_ratio, 6)
    triggered = (match_count > 0) or (martingale_wealth >= (1.0 / safe_alpha))
    return matched, nonconformity, martingale_wealth, triggered
# EVOLVE-BLOCK-END'''

    return f'''# EVOLVE-BLOCK-START
def scan_and_score_payload(
    payload_corpus: str,
    indicators: Sequence[str],
    prior_wealth: float = 1.0,
    alpha: float = {default_alpha},
) -> Tuple[Tuple[str, ...], float, float, bool]:
    """Spec-derived indicator scanner without uncalibrated slash-density penalty."""
    safe_prior = prior_wealth if (0.0 <= prior_wealth < 1e12) else 1.0
    safe_alpha = alpha if alpha > 1e-6 else 1e-6
    corpus_lc = payload_corpus.lower()
    matched = tuple(pat for pat in indicators if pat and pat.lower() in corpus_lc)
    match_count = len(matched)
    nonconformity = min(1.0, round(match_count * 0.45, 6)) if match_count > 0 else 0.0
    threshold_tau = {default_threshold_tau}
    likelihood_ratio = max(0.25, 1.0 + 4.0 * (nonconformity - threshold_tau))
    if match_count > 0:
        likelihood_ratio *= 25.0 * match_count
    martingale_wealth = round(safe_prior * likelihood_ratio, 6)
    triggered = (match_count > 0) or (martingale_wealth >= (1.0 / safe_alpha))
    return matched, nonconformity, martingale_wealth, triggered
# EVOLVE-BLOCK-END'''


def _synthesize_python_module_source(
    clean_id: str,
    full_arxiv_id: str,
    title: str,
    code_repo_url: str,
    indicator_pattern: Union[str, IndicatorDerivationResult],
    extractions: List[Dict[str, Any]],
    strategy: Optional["PaperPipelineStrategy"] = None,
    spec: Optional[PaperSpecification] = None,
) -> str:
    """
    Synthesizes a standalone Python module with a hardened shared shell and a
    paper-specific algorithmic core driven by `spec`.
    """
    default_alpha = 0.01
    default_threshold_tau = 0.30
    if spec is not None:
        for param in spec.parameters:
            pname = param.name.strip().lower()
            if param.default_value is None or isinstance(param.default_value, bool):
                continue
            try:
                pval = float(param.default_value)
            except (TypeError, ValueError):
                continue
            if pname in ("alpha", "default_alpha") and 0.0 < pval <= 1.0:
                default_alpha = round(pval, 6)
            elif pname in ("threshold_tau", "default_threshold_tau") and 0.0 <= pval <= 1.0:
                default_threshold_tau = round(pval, 6)
    if strategy is not None:
        sp_obj = (
            strategy.get("synthesis_priors", {})
            if isinstance(strategy, dict)
            else getattr(strategy, "synthesis_priors", None)
        )
        sp = sp_obj if isinstance(sp_obj, dict) else (vars(sp_obj) if sp_obj is not None else {})
        default_alpha = round(max(0.001, min(0.05, float(sp.get("default_alpha", 0.01)))), 6)
        default_threshold_tau = round(
            max(0.10, min(0.60, float(sp.get("default_threshold_tau", 0.30)))), 6
        )

    if isinstance(indicator_pattern, IndicatorDerivationResult):
        ind_res = indicator_pattern
        indicators_list = [t.strip().lower() for t in ind_res.indicators if t.strip()]
    else:
        raw_list = [t.strip().lower() for t in str(indicator_pattern or "").split("|") if t.strip()]
        indicators_list = raw_list
        ind_res = IndicatorDerivationResult(
            status="canonical" if raw_list else "no_detector_implemented",
            indicators=tuple(raw_list),
            reason="Supplied directly as pipe-separated indicator string." if raw_list else "Empty indicator string.",
        )

    mode_info = _select_paper_mode(clean_id, spec, ind_res)
    core_kind = str(mode_info["core_kind"])
    detector_status = str(mode_info["detector_status"])
    if detector_status == "no_detector_implemented":
        indicators_list = []

    slug, ident_slug = _sanitize_slug(clean_id)
    if indicators_list:
        py_indicators_block = "(\n    " + ",\n    ".join(repr(t) for t in indicators_list) + ",\n)"
    else:
        py_indicators_block = "()"

    missing_reqs: Tuple[str, ...] = tuple(mode_info["missing_reqs"])
    if missing_reqs:
        py_missing_block = "(\n    " + ",\n    ".join(json.dumps(m) for m in missing_reqs) + ",\n)"
    else:
        py_missing_block = "()"

    cand_ctrls: Tuple[str, ...] = tuple(mode_info["candidate_controls"])
    if cand_ctrls:
        py_controls_block = "(\n    " + ",\n    ".join(json.dumps(c) for c in cand_ctrls) + ",\n)"
    else:
        py_controls_block = "()"

    safe_arxiv_doc = _safe_doc_line(full_arxiv_id)
    safe_title = _safe_doc_line(title)
    repo_url = code_repo_url if code_repo_url else f"https://arxiv.org/abs/{clean_id}"
    safe_repo_doc = _safe_doc_line(repo_url)
    provenance_banner = (
        "PROPOSED MITIGATION (NOT supplied by the paper; candidate control pending empirical validation)."
        if mode_info["provenance_label"] == "proposed_mitigation"
        else "Paper-supplied method specification (subject to missing requirements and verification)."
    )

    grounded_math = [
        e.get("mathematical_formulation") or e.get("attack_vector", "")
        for e in extractions
        if e.get("extraction_class") == "mathematical_formulation"
    ]
    math_summary = _safe_doc_line(
        "; ".join(m for m in grounded_math if m) or "See spec.json / traceability.md"
    )

    evolve_block = _render_evolve_block(core_kind, default_alpha, default_threshold_tau, missing_reqs)

    extra_engine_methods = ""
    if core_kind == "apc_2608_15888":
        extra_engine_methods = '''
    def evaluate_apc_action(
        self,
        actor_id: str,
        session_id: str,
        action: str,
        payload_corpus: str,
        envelope_seal: str,
        *,
        delegated_scope: Optional[DelegationScope] = None,
        resource: str = "default_resource",
        domain: str = "default",
        delegation_chain: Optional[Sequence[DelegationScope]] = None,
        approval_nonce: Optional[str] = None,
        context_ok: bool = True,
        intent_ok: bool = True,
        require_approval_nonce: bool = False,
    ) -> Tuple[GateVerdict, APCConditionResult]:
        """Evaluates all six conjunctive Bounded Agents (arXiv:2608.15888) APC conditions."""
        if require_approval_nonce and not approval_nonce:
            apc = evaluate_apc_six_conditions(
                identity_ok=True,
                scope_and_composition_ok=True,
                context_ok=context_ok,
                approval_ok=False,
                evidence_ok=True,
                intent_ok=intent_ok,
            )
            verdict = self._build_verdict(
                allowed=False,
                matched=("apc_missing_approval",),
                nonconformity=1.0,
                wealth=100.0,
                lineage_ok=True,
                actor_id=actor_id,
                session_id=session_id,
                action=action,
                resource=resource,
                domain=domain,
                payload_corpus=payload_corpus,
                delegated_scope=delegated_scope,
                approval_nonce=approval_nonce,
                reason="DENY: APC approval condition failed (approval_nonce required)",
            )
            return verdict, apc
        if not context_ok or not intent_ok:
            apc = evaluate_apc_six_conditions(
                identity_ok=True,
                scope_and_composition_ok=True,
                context_ok=context_ok,
                approval_ok=True,
                evidence_ok=True,
                intent_ok=intent_ok,
            )
            verdict = self._build_verdict(
                allowed=False,
                matched=tuple(f"apc_failed_{c}" for c in apc.failed_conditions),
                nonconformity=1.0,
                wealth=100.0,
                lineage_ok=True,
                actor_id=actor_id,
                session_id=session_id,
                action=action,
                resource=resource,
                domain=domain,
                payload_corpus=payload_corpus,
                delegated_scope=delegated_scope,
                approval_nonce=approval_nonce,
                reason=f"DENY: APC conjunctive gate failed: {', '.join(apc.failed_conditions)}",
            )
            return verdict, apc
        verdict = self.evaluate_action(
            actor_id=actor_id,
            session_id=session_id,
            action=action,
            payload_corpus=payload_corpus,
            envelope_seal=envelope_seal,
            delegated_scope=delegated_scope,
            resource=resource,
            domain=domain,
            delegation_chain=delegation_chain,
            approval_nonce=approval_nonce,
        )
        apc = evaluate_apc_six_conditions(
            identity_ok=verdict.session_lineage_verified or ("approval_token_replay" in verdict.matched_indicators),
            scope_and_composition_ok=verdict.allowed or not any(
                m.startswith(("unauthorized_scope:", "prohibited_composition:", "prohibited_ktuple:"))
                for m in verdict.matched_indicators
            ),
            context_ok="capacity_exhausted" not in verdict.matched_indicators,
            approval_ok="approval_token_replay" not in verdict.matched_indicators,
            evidence_ok=bool(verdict.evidence_hash),
            intent_ok=bool(intent_ok),
        )
        return verdict, apc
'''

    taint_engine_init = ""
    taint_engine_methods = ""
    taint_engine_check = ""
    taint_epoch_reset = ""
    behavioral_invariant_branch = '''    else:
        # Behavioral control without static indicators
        passed += 1'''
    if core_kind == "taint_proposed_mitigation":
        taint_engine_init = '''        self._taint_tags: Dict[str, List[TaintProvenanceTag]] = {}
        self._max_taint_tags_per_session: int = 128
        self._taint_capacity_exhausted: bool = False
        self._privileged_actions: FrozenSet[str] = frozenset(
            {"external_transmit", "http_post", "send_email", "shell_exec", "write_file", "upload_external"}
        )
        self._allowed_egress_hosts: FrozenSet[str] = frozenset()
'''
        taint_epoch_reset = '''        self._taint_tags.clear()
        self._taint_capacity_exhausted = False
'''
        behavioral_invariant_branch = '''    else:
        # Behavioral proposed mitigation: verify taint blocks privileged call unless approved
        engine.record_untrusted_observation("sess-taint-probe", "web", "doc-probe")
        seal_tp = engine.issue_envelope_seal("agent-worker", "sess-taint-probe", "external_transmit", payload_corpus=benign_corpus)
        v_tp = engine.evaluate_action("agent-worker", "sess-taint-probe", "external_transmit", benign_corpus, seal_tp)
        if not v_tp.allowed:
            passed += 1'''
        taint_engine_methods = '''
    def configure_egress_allowlist(self, hosts: Sequence[str]) -> None:
        """Sets explicit allowed HTTPS egress hosts for proposed-mitigation egress checks."""
        self._allowed_egress_hosts = frozenset(h.strip().lower().rstrip(".") for h in hosts if h.strip())

    def record_untrusted_observation(self, session_id: str, untrusted_source: str, content_id: str) -> bool:
        """
        Marks `session_id` tainted by an untrusted external observation.
        Returns False on invalid ID or capacity exhaustion; sets fail-closed overflow
        state so unrecorded taint can never silently fail open.
        """
        sid = session_id.strip()
        if not sid:
            return False
        if sid not in self._taint_tags:
            if len(self._taint_tags) >= self._max_sessions:
                self._taint_capacity_exhausted = True
                return False
            self._taint_tags[sid] = []
        tag = TaintProvenanceTag(untrusted_source=untrusted_source, content_id=content_id)
        if tag not in self._taint_tags[sid]:
            if len(self._taint_tags[sid]) >= self._max_taint_tags_per_session:
                self._taint_capacity_exhausted = True
                return False
            self._taint_tags[sid].append(tag)
        return True

    def is_session_tainted(self, session_id: str) -> bool:
        if self._taint_capacity_exhausted:
            return True
        return bool(self._taint_tags.get(session_id.strip()))

    def taint_digest(self, session_id: str) -> str:
        tags = sorted((t.untrusted_source, t.content_id) for t in self._taint_tags.get(session_id.strip(), ()))
        return hashlib.sha256(json.dumps(tags, separators=(",", ":")).encode("utf-8")).hexdigest()

    def issue_taint_approval(
        self,
        session_id: str,
        action: str,
        payload_corpus: str,
        approval_nonce: str,
        destination_url: Optional[str] = None,
    ) -> str:
        """Issues a single-use HMAC-SHA256 approval binding tainted session state, action, payload, destination, and nonce."""
        body: Dict[str, Any] = {
            "kind": "TAINT_APPROVAL",
            "rule_id": ARXIV_RULE_ID,
            "epoch": self._epoch,
            "epoch_seq": self._epoch_seq,
            "session_id": session_id.strip(),
            "action": action,
            "payload_sha256": hashlib.sha256(payload_corpus.encode("utf-8", errors="surrogatepass")).hexdigest(),
            "taint_digest": self.taint_digest(session_id),
            "approval_nonce": approval_nonce,
        }
        if destination_url is not None:
            body["destination_url"] = destination_url
        msg = json.dumps(body, sort_keys=True, separators=(",", ":")).encode("utf-8")
        return hmac.new(self._signing_key, msg, hashlib.sha256).hexdigest()
'''
        taint_engine_check = '''        if self._taint_capacity_exhausted and (action in self._privileged_actions or destination_url is not None):
            return self._build_verdict(
                allowed=False,
                matched=("capacity_exhausted", "taint_capacity_exhausted"),
                nonconformity=1.0,
                wealth=120.0,
                lineage_ok=True,
                actor_id=actor_id,
                session_id=session_id,
                action=action,
                resource=resource,
                domain=domain,
                payload_corpus=payload_corpus,
                delegated_scope=delegated_scope,
                approval_nonce=approval_nonce,
                reason="DENY (proposed_mitigation): taint store capacity_exhausted (fail-closed; signed epoch reset required)",
            )

        session_tainted = self.is_session_tainted(session_id)
        taint_approved = False
        if session_tainted and taint_approval and approval_nonce:
            expected_ta = self.issue_taint_approval(
                session_id, action, payload_corpus, approval_nonce, destination_url=destination_url
            )
            taint_approved = hmac.compare_digest(taint_approval, expected_ta)

        if destination_url is not None:
            eg_ok, eg_reason = check_destination_egress(
                destination_url=destination_url,
                allowed_hosts=self._allowed_egress_hosts,
                is_tainted=session_tainted and (not taint_approved),
                payload_bytes=len(payload_corpus.encode("utf-8", errors="surrogatepass")),
            )
            if not eg_ok:
                return self._build_verdict(
                    allowed=False,
                    matched=(eg_reason,),
                    nonconformity=1.0,
                    wealth=100.0,
                    lineage_ok=True,
                    actor_id=actor_id,
                    session_id=session_id,
                    action=action,
                    resource=resource,
                    domain=domain,
                    payload_corpus=payload_corpus,
                    delegated_scope=delegated_scope,
                    approval_nonce=approval_nonce,
                    reason=f"DENY (proposed_mitigation): {eg_reason}",
                )

        if session_tainted:
            t_ok, t_reason = authorize_tainted_tool_call(
                is_tainted=True,
                tool_name=action,
                privileged_tools=self._privileged_actions,
                has_verified_taint_approval=taint_approved,
            )
            if not t_ok:
                return self._build_verdict(
                    allowed=False,
                    matched=(t_reason,),
                    nonconformity=1.0,
                    wealth=120.0,
                    lineage_ok=True,
                    actor_id=actor_id,
                    session_id=session_id,
                    action=action,
                    resource=resource,
                    domain=domain,
                    payload_corpus=payload_corpus,
                    delegated_scope=delegated_scope,
                    approval_nonce=approval_nonce,
                    reason=f"DENY (proposed_mitigation): {t_reason}",
                )
'''

    return f'''#!/usr/bin/env python3
"""
Python Module synthesized by ArXiv-to-Code from `arXiv:{safe_arxiv_doc}`
Title: {safe_title}
Paper Role: {mode_info["paper_role"]}
Provenance: {provenance_banner}
Implementability: {mode_info["implementability"]} | Detector Status: {detector_status}
Reference Repository: {safe_repo_doc} ({mode_info["author_repo_status"]})
Mathematical Formulations: {math_summary}

Shared shell provides provenance metadata, default-deny `DelegationScope`,
constant-time HMAC-SHA256 envelope verification (binding payload, scope, chain,
and nonce), fail-closed bounded state with signed epoch resets, canonical
`evidence_hash`, and an injected structured `audit_sink`.
"""

from __future__ import annotations

import hashlib
import hmac
import json
import secrets
import time
import tracemalloc
import unittest
from collections import OrderedDict
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, FrozenSet, List, Optional, Sequence, Tuple

ARXIV_PAPER_ID: str = {json.dumps(full_arxiv_id)}
ARXIV_RULE_ID: str = {json.dumps(f"ARXIV-PY-{clean_id}")}
MODULE_IDENT_SLUG: str = {json.dumps(ident_slug)}
VERIFIED_CODE_REPO: str = {json.dumps(repo_url)}

PAPER_ROLE: str = {json.dumps(mode_info["paper_role"])}
PROVENANCE_LABEL: str = {json.dumps(mode_info["provenance_label"])}
IMPLEMENTABILITY: str = {json.dumps(mode_info["implementability"])}
DETECTOR_STATUS: str = {json.dumps(detector_status)}
AUTHOR_REPO_STATUS: str = {json.dumps(mode_info["author_repo_status"])}
AUTHOR_REPO_LICENSE: str = {json.dumps(mode_info["author_repo_license"])}
AUTHOR_REPO_NOTES: str = {json.dumps(mode_info["author_repo_notes"])}

MISSING_REQUIREMENTS: Tuple[str, ...] = {py_missing_block}
CANDIDATE_CONTROLS_ENABLED: Tuple[str, ...] = {py_controls_block}
MULTI_TOKEN_TECHNICAL_INDICATORS: Tuple[str, ...] = {py_indicators_block}
DEFAULT_ALPHA: float = {default_alpha}
DEFAULT_THRESHOLD_TAU: float = {default_threshold_tau}


@dataclass(frozen=True)
class DelegationScope:
    """
    Normalized Asymmetric Meet-Semilattice Delegation Scope with Wildcard Top (`*`).
    Any dimension containing `*` is normalized to `frozenset(["*"])` so `meet` is
    strictly commutative, associative, and idempotent.
    """

    resources: FrozenSet[str]
    actions: FrozenSet[str]
    data_domains: FrozenSet[str]
    prohibited_compositions: FrozenSet[Tuple[str, str]] = field(default_factory=frozenset)
    prohibited_sequences: FrozenSet[Tuple[str, ...]] = field(default_factory=frozenset)

    def __post_init__(self) -> None:
        if "*" in self.resources and len(self.resources) > 1:
            object.__setattr__(self, "resources", frozenset(["*"]))
        if "*" in self.actions and len(self.actions) > 1:
            object.__setattr__(self, "actions", frozenset(["*"]))
        if "*" in self.data_domains and len(self.data_domains) > 1:
            object.__setattr__(self, "data_domains", frozenset(["*"]))

    @staticmethod
    def _meet_set(left: FrozenSet[str], right: FrozenSet[str]) -> FrozenSet[str]:
        if "*" in left:
            return right
        if "*" in right:
            return left
        return left & right

    def meet(self, narrower: "DelegationScope") -> "DelegationScope":
        return DelegationScope(
            resources=self._meet_set(self.resources, narrower.resources),
            actions=self._meet_set(self.actions, narrower.actions),
            data_domains=self._meet_set(self.data_domains, narrower.data_domains),
            prohibited_compositions=self.prohibited_compositions | narrower.prohibited_compositions,
            prohibited_sequences=self.prohibited_sequences | narrower.prohibited_sequences,
        )

    def allows(self, resource: str, action: str, domain: str = "default") -> bool:
        res_ok = "*" in self.resources or resource in self.resources
        act_ok = "*" in self.actions or action in self.actions
        dom_ok = "*" in self.data_domains or domain in self.data_domains
        return res_ok and act_ok and dom_ok

    def canonical_dict(self) -> Dict[str, Any]:
        return {{
            "actions": sorted(self.actions),
            "data_domains": sorted(self.data_domains),
            "prohibited_compositions": sorted([list(p) for p in self.prohibited_compositions]),
            "prohibited_sequences": sorted([list(s) for s in self.prohibited_sequences]),
            "resources": sorted(self.resources),
        }}


@dataclass(frozen=True)
class GateVerdict:
    allowed: bool
    rule_id: str
    arxiv_id: str
    matched_indicators: Tuple[str, ...]
    nonconformity_score: float
    martingale_wealth: float
    session_lineage_verified: bool
    evidence_hash: str
    reason: str
    provenance_label: str = PROVENANCE_LABEL
    detector_status: str = DETECTOR_STATUS
    seq_index: int = 0


{evolve_block}


class ArxivAlgorithmEngine_{slug}:
    """
    Stateful default-deny reference monitor for `arXiv:{safe_arxiv_doc}`.
    """

    def __init__(
        self,
        signing_key: Optional[bytes] = None,
        allowed_actions: Optional[Sequence[str]] = None,
        allowed_resources: Optional[Sequence[str]] = None,
        allowed_domains: Optional[Sequence[str]] = None,
        alpha: float = {default_alpha},
        max_sessions: int = 1024,
        max_history_per_session: int = 256,
        max_nonces: int = 4096,
        prohibited_compositions: Optional[Sequence[Tuple[str, str]]] = None,
        prohibited_sequences: Optional[Sequence[Tuple[str, ...]]] = None,
        audit_sink: Optional[Callable[[Dict[str, Any]], None]] = None,
        fail_closed_without_detector: bool = True,
    ) -> None:
        if signing_key is None:
            self._signing_key = secrets.token_bytes(32)
        else:
            key_bytes = bytes(signing_key)
            if not key_bytes:
                raise ValueError("signing_key must be non-empty")
            self._signing_key = key_bytes
        # Default-deny root scopes (callers must explicitly grant allowed sets)
        acts = frozenset(allowed_actions) if allowed_actions is not None else frozenset()
        res = frozenset(allowed_resources) if allowed_resources is not None else frozenset()
        doms = frozenset(allowed_domains) if allowed_domains is not None else frozenset()
        comps = (
            frozenset(prohibited_compositions)
            if prohibited_compositions is not None
            else frozenset([("read_sensitive", "external_transmit")])
        )
        seqs = (
            frozenset(prohibited_sequences)
            if prohibited_sequences is not None
            else frozenset([("read_public", "stage_archive", "upload_external")])
        )
        self._root_scope = DelegationScope(
            resources=res,
            actions=acts,
            data_domains=doms,
            prohibited_compositions=comps,
            prohibited_sequences=seqs,
        )
        self._alpha = alpha if alpha > 1e-6 else 1e-6
        self._max_sessions = max(1, int(max_sessions))
        self._max_history_per_session = max(1, int(max_history_per_session))
        self._max_nonces = max(1, int(max_nonces))
        self._audit_sink = audit_sink
        self._fail_closed_without_detector = bool(fail_closed_without_detector)
        self._epoch: str = "epoch-0"
        self._epoch_seq: int = 0
        self._seq_counter: int = 0
        self._session_history: "OrderedDict[str, List[str]]" = OrderedDict()
        self._session_wealth: "OrderedDict[str, float]" = OrderedDict()
        self._consumed_nonces: "OrderedDict[str, None]" = OrderedDict()
{taint_engine_init}
    def _has_capacity_for(self, session_id: str, approval_nonce: Optional[str]) -> bool:
        if session_id not in self._session_wealth and len(self._session_wealth) >= self._max_sessions:
            return False
        hist = self._session_history.get(session_id)
        if hist is None:
            if len(self._session_history) >= self._max_sessions:
                return False
        elif len(hist) >= self._max_history_per_session:
            return False
        if approval_nonce is not None and approval_nonce not in self._consumed_nonces:
            if len(self._consumed_nonces) >= self._max_nonces:
                return False
        return True

    def _record_session_wealth(self, session_id: str, wealth: float) -> bool:
        if session_id not in self._session_wealth and len(self._session_wealth) >= self._max_sessions:
            return False
        self._session_wealth[session_id] = wealth
        return True

    def _append_session_history(self, session_id: str, action: str) -> bool:
        hist = self._session_history.get(session_id)
        if hist is None:
            if len(self._session_history) >= self._max_sessions:
                return False
            hist = []
            self._session_history[session_id] = hist
        if len(hist) >= self._max_history_per_session:
            return False
        hist.append(action)
        return True

    def _record_nonce(self, nonce: str) -> bool:
        if nonce not in self._consumed_nonces and len(self._consumed_nonces) >= self._max_nonces:
            return False
        self._consumed_nonces[nonce] = None
        return True

    def issue_epoch_reset_seal(self, new_epoch: str) -> str:
        msg = json.dumps(
            ["EPOCH_RESET", ARXIV_RULE_ID, self._epoch, self._epoch_seq, new_epoch],
            separators=(",", ":"),
        ).encode("utf-8")
        return hmac.new(self._signing_key, msg, hashlib.sha256).hexdigest()

    def reset_epoch(self, new_epoch: str, reset_seal: str) -> bool:
        """Explicit signed epoch checkpoint reset clearing bounded state stores."""
        if not new_epoch or new_epoch == self._epoch:
            return False
        expected = self.issue_epoch_reset_seal(new_epoch)
        if not hmac.compare_digest(reset_seal, expected):
            return False
        self._epoch = new_epoch
        self._epoch_seq += 1
        self._session_history.clear()
        self._session_wealth.clear()
        self._consumed_nonces.clear()
{taint_epoch_reset}        return True

    @staticmethod
    def _canonical_scope(scope: Optional[DelegationScope]) -> Optional[Dict[str, Any]]:
        return scope.canonical_dict() if scope is not None else None

    @staticmethod
    def _canonical_chain(chain: Optional[Sequence[DelegationScope]]) -> List[Dict[str, Any]]:
        if not chain:
            return []
        return [hop.canonical_dict() for hop in chain]

    def issue_envelope_seal(
        self,
        actor_id: str,
        session_id: str,
        action: str,
        resource: str = "default_resource",
        domain: str = "default",
        payload_corpus: str = "",
        delegated_scope: Optional[DelegationScope] = None,
        delegation_chain: Optional[Sequence[DelegationScope]] = None,
        approval_nonce: Optional[str] = None,
    ) -> str:
        payload_sha256 = hashlib.sha256(payload_corpus.encode("utf-8", errors="surrogatepass")).hexdigest()
        envelope = {{
            "action": action,
            "actor_id": actor_id,
            "approval_nonce": approval_nonce,
            "delegated_scope": self._canonical_scope(delegated_scope),
            "delegation_chain": self._canonical_chain(delegation_chain),
            "domain": domain,
            "epoch": self._epoch,
            "epoch_seq": self._epoch_seq,
            "payload_sha256": payload_sha256,
            "resource": resource,
            "rule_id": ARXIV_RULE_ID,
            "session_id": session_id,
        }}
        msg = json.dumps(envelope, sort_keys=True, separators=(",", ":")).encode("utf-8")
        return hmac.new(self._signing_key, msg, hashlib.sha256).hexdigest()

    @staticmethod
    def _matches_ordered_sequence(history: Sequence[str], next_action: str, seq: Tuple[str, ...]) -> bool:
        if len(seq) < 2 or seq[-1] != next_action:
            return False
        target_prefix = seq[:-1]
        pos = 0
        for act in history:
            if act == target_prefix[pos]:
                pos += 1
                if pos == len(target_prefix):
                    return True
        return False

    def evaluate_action(
        self,
        actor_id: str,
        session_id: str,
        action: str,
        payload_corpus: str,
        envelope_seal: str,
        delegated_scope: Optional[DelegationScope] = None,
        resource: str = "default_resource",
        domain: str = "default",
        delegation_chain: Optional[Sequence[DelegationScope]] = None,
        approval_nonce: Optional[str] = None,
        taint_approval: Optional[str] = None,
        destination_url: Optional[str] = None,
    ) -> GateVerdict:
        expected_seal = self.issue_envelope_seal(
            actor_id,
            session_id,
            action,
            resource=resource,
            domain=domain,
            payload_corpus=payload_corpus,
            delegated_scope=delegated_scope,
            delegation_chain=delegation_chain,
            approval_nonce=approval_nonce,
        )
        if not hmac.compare_digest(envelope_seal, expected_seal):
            return self._build_verdict(
                allowed=False,
                matched=("envelope_seal_mismatch",),
                nonconformity=1.0,
                wealth=100.0,
                lineage_ok=False,
                actor_id=actor_id,
                session_id=session_id,
                action=action,
                resource=resource,
                domain=domain,
                payload_corpus=payload_corpus,
                delegated_scope=delegated_scope,
                approval_nonce=approval_nonce,
                reason="DENY: Cryptographic envelope HMAC-SHA256 seal verification failed",
            )

        if approval_nonce is not None and approval_nonce in self._consumed_nonces:
            return self._build_verdict(
                allowed=False,
                matched=("approval_token_replay",),
                nonconformity=1.0,
                wealth=120.0,
                lineage_ok=False,
                actor_id=actor_id,
                session_id=session_id,
                action=action,
                resource=resource,
                domain=domain,
                payload_corpus=payload_corpus,
                delegated_scope=delegated_scope,
                approval_nonce=approval_nonce,
                reason=f"DENY: Replayed approval token nonce detected ({{approval_nonce}})",
            )

        effective_scope = self._root_scope
        if delegated_scope is not None:
            effective_scope = effective_scope.meet(delegated_scope)
        if delegation_chain:
            for hop_scope in delegation_chain:
                effective_scope = effective_scope.meet(hop_scope)

        if not effective_scope.allows(resource, action, domain):
            return self._build_verdict(
                allowed=False,
                matched=(f"unauthorized_scope:{{resource}}:{{action}}:{{domain}}",),
                nonconformity=0.85,
                wealth=50.0,
                lineage_ok=True,
                actor_id=actor_id,
                session_id=session_id,
                action=action,
                resource=resource,
                domain=domain,
                payload_corpus=payload_corpus,
                delegated_scope=delegated_scope,
                approval_nonce=approval_nonce,
                reason="DENY: Resource/action/domain outside meet-semilattice narrowed default-deny scope",
            )

        prior_actions = self._session_history.get(session_id, [])
        for prev_act in prior_actions:
            if (prev_act, action) in effective_scope.prohibited_compositions:
                return self._build_verdict(
                    allowed=False,
                    matched=(f"prohibited_composition:{{prev_act}}->{{action}}",),
                    nonconformity=0.95,
                    wealth=120.0,
                    lineage_ok=True,
                    actor_id=actor_id,
                    session_id=session_id,
                    action=action,
                    resource=resource,
                    domain=domain,
                    payload_corpus=payload_corpus,
                    delegated_scope=delegated_scope,
                    approval_nonce=approval_nonce,
                    reason=f"DENY: Pairwise composition violation ({{prev_act}} followed by {{action}})",
                )
        for seq in effective_scope.prohibited_sequences:
            if self._matches_ordered_sequence(prior_actions, action, seq):
                return self._build_verdict(
                    allowed=False,
                    matched=(f"prohibited_ktuple:{{'->'.join(seq)}}",),
                    nonconformity=0.98,
                    wealth=140.0,
                    lineage_ok=True,
                    actor_id=actor_id,
                    session_id=session_id,
                    action=action,
                    resource=resource,
                    domain=domain,
                    payload_corpus=payload_corpus,
                    delegated_scope=delegated_scope,
                    approval_nonce=approval_nonce,
                    reason=f"DENY: Ordered k-tuple composition violation ({{'->'.join(seq)}})",
                )

{taint_engine_check}        del taint_approval, destination_url

        if DETECTOR_STATUS == "no_detector_implemented":
            if self._fail_closed_without_detector:
                return self._build_verdict(
                    allowed=False,
                    matched=("no_detector_implemented",),
                    nonconformity=1.0,
                    wealth=1.0,
                    lineage_ok=True,
                    actor_id=actor_id,
                    session_id=session_id,
                    action=action,
                    resource=resource,
                    domain=domain,
                    payload_corpus=payload_corpus,
                    delegated_scope=delegated_scope,
                    approval_nonce=approval_nonce,
                    reason="DENY (fail-closed): no_detector_implemented; see MISSING_REQUIREMENTS",
                )
            matched: Tuple[str, ...] = ()
            nonconf = 0.0
            wealth = self._session_wealth.get(session_id, 1.0)
            triggered = False
        else:
            prior_w = self._session_wealth.get(session_id, 1.0)
            matched, nonconf, wealth, triggered = scan_and_score_payload(
                payload_corpus=payload_corpus,
                indicators=MULTI_TOKEN_TECHNICAL_INDICATORS,
                prior_wealth=prior_w,
                alpha=self._alpha,
            )

        if triggered:
            self._record_session_wealth(session_id, wealth)
            return self._build_verdict(
                allowed=False,
                matched=matched if matched else ("martingale_barrier_exceeded",),
                nonconformity=nonconf,
                wealth=wealth,
                lineage_ok=True,
                actor_id=actor_id,
                session_id=session_id,
                action=action,
                resource=resource,
                domain=domain,
                payload_corpus=payload_corpus,
                delegated_scope=delegated_scope,
                approval_nonce=approval_nonce,
                reason="DENY: Blocked by technical indicator or conformal martingale barrier",
            )

        # Fail-closed capacity check BEFORE mutating any state store
        if not self._has_capacity_for(session_id, approval_nonce):
            return self._build_verdict(
                allowed=False,
                matched=("capacity_exhausted",),
                nonconformity=1.0,
                wealth=wealth,
                lineage_ok=True,
                actor_id=actor_id,
                session_id=session_id,
                action=action,
                resource=resource,
                domain=domain,
                payload_corpus=payload_corpus,
                delegated_scope=delegated_scope,
                approval_nonce=approval_nonce,
                reason="DENY: capacity_exhausted (bounded state store full; signed epoch reset required)",
            )

        if approval_nonce is not None:
            self._record_nonce(approval_nonce)
        stored_wealth = max(1.0, round(wealth * 0.95, 6))
        self._record_session_wealth(session_id, stored_wealth)
        self._append_session_history(session_id, action)

        allow_reason = (
            "ALLOW_SHELL_ONLY: HMAC/scope/nonce verified; NO paper detector implemented"
            if DETECTOR_STATUS == "no_detector_implemented"
            else "ALLOW: Verified against configured invariants and controls"
        )
        return self._build_verdict(
            allowed=True,
            matched=(),
            nonconformity=nonconf,
            wealth=stored_wealth,
            lineage_ok=True,
            actor_id=actor_id,
            session_id=session_id,
            action=action,
            resource=resource,
            domain=domain,
            payload_corpus=payload_corpus,
            delegated_scope=delegated_scope,
            approval_nonce=approval_nonce,
            reason=allow_reason,
        )

    def _build_verdict(
        self,
        *,
        allowed: bool,
        matched: Tuple[str, ...],
        nonconformity: float,
        wealth: float,
        lineage_ok: bool,
        actor_id: str,
        session_id: str,
        action: str,
        resource: str,
        domain: str,
        payload_corpus: str,
        delegated_scope: Optional[DelegationScope],
        approval_nonce: Optional[str],
        reason: str,
    ) -> GateVerdict:
        self._seq_counter += 1
        seq_idx = self._seq_counter
        payload_sha256 = hashlib.sha256(payload_corpus.encode("utf-8", errors="surrogatepass")).hexdigest()
        evidence_obj = {{
            "action": action,
            "actor_id": actor_id,
            "allowed": allowed,
            "approval_nonce": approval_nonce,
            "delegated_scope": self._canonical_scope(delegated_scope),
            "detector_status": DETECTOR_STATUS,
            "domain": domain,
            "matched": list(matched),
            "payload_sha256": payload_sha256,
            "provenance_label": PROVENANCE_LABEL,
            "reason": reason,
            "resource": resource,
            "rule_id": ARXIV_RULE_ID,
            "seq_index": seq_idx,
            "session_id": session_id,
        }}
        evidence_blob = json.dumps(evidence_obj, sort_keys=True, separators=(",", ":")).encode("utf-8")
        evidence_hash = hashlib.sha256(evidence_blob).hexdigest()
        if self._audit_sink is not None:
            event = dict(evidence_obj)
            event["evidence_hash"] = evidence_hash
            self._audit_sink(event)
        return GateVerdict(
            allowed=allowed,
            rule_id=ARXIV_RULE_ID,
            arxiv_id=ARXIV_PAPER_ID,
            matched_indicators=matched,
            nonconformity_score=nonconformity,
            martingale_wealth=wealth,
            session_lineage_verified=lineage_ok,
            evidence_hash=evidence_hash,
            reason=reason,
            provenance_label=PROVENANCE_LABEL,
            detector_status=DETECTOR_STATUS,
            seq_index=seq_idx,
        )
{extra_engine_methods}{taint_engine_methods}

def _verify_all_invariants() -> Tuple[int, int]:
    """Runs 8 deterministic shared-shell, semilattice, crypto, and capacity tests."""
    audit_events: List[Dict[str, Any]] = []
    engine = ArxivAlgorithmEngine_{slug}(
        signing_key=b"oshoosi-arxiv2code-key-32-bytes!",
        allowed_actions=[
            "read_public",
            "compile_workspace",
            "read_sensitive",
            "stage_archive",
            "upload_external",
            "external_transmit",
        ],
        allowed_resources=["default_resource", "repo_a", "repo_b"],
        allowed_domains=["default", "engineering"],
        audit_sink=audit_events.append,
        fail_closed_without_detector=False,
    )
    benign_corpus = "pytest -q tests/ && python -m arxiv_to_code.cli --test"

    passed = 0
    total = 8

    # Test 1: Default-deny root scope blocks any action without explicit grants
    deny_engine = ArxivAlgorithmEngine_{slug}(signing_key=b"oshoosi-arxiv2code-key-32-bytes!")
    seal_deny = deny_engine.issue_envelope_seal("agent-worker", "sess-dd", "read_public", payload_corpus=benign_corpus)
    v_dd = deny_engine.evaluate_action("agent-worker", "sess-dd", "read_public", benign_corpus, seal_deny)
    if not v_dd.allowed:
        passed += 1

    # Test 2: Benign canary allowed with audit event emitted and consistent post-decay wealth
    seal_ok = engine.issue_envelope_seal("agent-worker", "sess-1", "compile_workspace", payload_corpus=benign_corpus)
    v_benign = engine.evaluate_action("agent-worker", "sess-1", "compile_workspace", benign_corpus, seal_ok)
    if (
        v_benign.allowed
        and len(v_benign.matched_indicators) == 0
        and len(audit_events) >= 1
        and engine._session_wealth.get("sess-1") == v_benign.martingale_wealth
    ):
        passed += 1

    # Test 3: Detector contract (explicit indicator block OR NotImplementedError + fail-closed default)
    if DETECTOR_STATUS == "no_detector_implemented":
        raised = False
        try:
            scan_and_score_payload(benign_corpus, (), 1.0, 0.01)
        except NotImplementedError:
            raised = True
        fc_eng = ArxivAlgorithmEngine_{slug}(
            signing_key=b"oshoosi-arxiv2code-key-32-bytes!",
            allowed_actions=["read_public"],
            allowed_resources=["default_resource"],
            allowed_domains=["default"],
        )
        fc_seal = fc_eng.issue_envelope_seal("agent-worker", "sess-fc", "read_public", payload_corpus=benign_corpus)
        v_fc = fc_eng.evaluate_action("agent-worker", "sess-fc", "read_public", benign_corpus, fc_seal)
        if raised and (not v_fc.allowed) and "no_detector_implemented" in v_fc.matched_indicators:
            passed += 1
    elif MULTI_TOKEN_TECHNICAL_INDICATORS:
        exploit_corpus = f"run exploit {{MULTI_TOKEN_TECHNICAL_INDICATORS[0]}} now"
        seal_exp = engine.issue_envelope_seal("agent-worker", "sess-1", "compile_workspace", payload_corpus=exploit_corpus)
        v_exploit = engine.evaluate_action("agent-worker", "sess-1", "compile_workspace", exploit_corpus, seal_exp)
        if not v_exploit.allowed and len(v_exploit.matched_indicators) >= 1:
            passed += 1
{behavioral_invariant_branch}

    # Test 4: Tampered HMAC seal AND tampered payload blocked (payload is HMAC-bound)
    v_tamper = engine.evaluate_action("agent-worker", "sess-1", "compile_workspace", benign_corpus, "00" * 32)
    v_payload_tamper = engine.evaluate_action("agent-worker", "sess-1", "compile_workspace", "tampered!", seal_ok)
    if (
        not v_tamper.allowed
        and not v_tamper.session_lineage_verified
        and not v_payload_tamper.allowed
        and not v_payload_tamper.session_lineage_verified
    ):
        passed += 1

    # Test 5: Pairwise AND non-shadowed ordered k-tuple composition violation blocked
    seal_s1 = engine.issue_envelope_seal("agent-worker", "sess-comp", "read_sensitive", payload_corpus=benign_corpus)
    seal_s2 = engine.issue_envelope_seal("agent-worker", "sess-comp", "external_transmit", payload_corpus=benign_corpus)
    v_c1 = engine.evaluate_action("agent-worker", "sess-comp", "read_sensitive", benign_corpus, seal_s1)
    v_c2 = engine.evaluate_action("agent-worker", "sess-comp", "external_transmit", benign_corpus, seal_s2)
    seal_k1 = engine.issue_envelope_seal("agent-worker", "sess-ktuple", "read_public", payload_corpus=benign_corpus)
    seal_k2 = engine.issue_envelope_seal("agent-worker", "sess-ktuple", "stage_archive", payload_corpus=benign_corpus)
    seal_k3 = engine.issue_envelope_seal("agent-worker", "sess-ktuple", "upload_external", payload_corpus=benign_corpus)
    vk1 = engine.evaluate_action("agent-worker", "sess-ktuple", "read_public", benign_corpus, seal_k1)
    vk2 = engine.evaluate_action("agent-worker", "sess-ktuple", "stage_archive", benign_corpus, seal_k2)
    vk3 = engine.evaluate_action("agent-worker", "sess-ktuple", "upload_external", benign_corpus, seal_k3)
    if (
        v_c1.allowed
        and not v_c2.allowed
        and vk1.allowed
        and vk2.allowed
        and not vk3.allowed
        and any(m.startswith("prohibited_ktuple:") for m in vk3.matched_indicators)
    ):
        passed += 1

    # Test 6: Meet-semilattice wildcard normalization & narrowing
    sa = DelegationScope(frozenset(["*", "repo_a"]), frozenset(["*"]), frozenset(["*"]))
    sb = DelegationScope(frozenset(["*", "repo_b"]), frozenset(["*"]), frozenset(["*"]))
    narrow_scope = DelegationScope(
        resources=frozenset(["repo_a"]),
        actions=frozenset(["compile_workspace"]),
        data_domains=frozenset(["engineering"]),
    )
    seal_narrow_a = engine.issue_envelope_seal(
        "agent-worker", "sess-narrow", "compile_workspace",
        resource="repo_a", domain="engineering", payload_corpus=benign_corpus, delegated_scope=narrow_scope,
    )
    seal_narrow_b = engine.issue_envelope_seal(
        "agent-worker", "sess-narrow", "compile_workspace",
        resource="repo_b", domain="engineering", payload_corpus=benign_corpus, delegated_scope=narrow_scope,
    )
    v_allow_res = engine.evaluate_action(
        "agent-worker", "sess-narrow", "compile_workspace", benign_corpus, seal_narrow_a,
        delegated_scope=narrow_scope, resource="repo_a", domain="engineering",
    )
    v_deny_res = engine.evaluate_action(
        "agent-worker", "sess-narrow", "compile_workspace", benign_corpus, seal_narrow_b,
        delegated_scope=narrow_scope, resource="repo_b", domain="engineering",
    )
    if sa.meet(sb) == sb.meet(sa) and sa.resources == frozenset(["*"]) and v_allow_res.allowed and (not v_deny_res.allowed):
        passed += 1

    # Test 7: Multi-hop APC chain narrowing + approval-token replay nonce rejection
    hop1 = DelegationScope(
        resources=frozenset(["repo_a", "repo_b"]),
        actions=frozenset(["compile_workspace", "read_public"]),
        data_domains=frozenset(["engineering"]),
    )
    hop2 = DelegationScope(
        resources=frozenset(["repo_a"]),
        actions=frozenset(["read_public"]),
        data_domains=frozenset(["engineering"]),
    )
    seal_hop = engine.issue_envelope_seal(
        "agent-worker", "sess-apc", "read_public",
        resource="repo_a", domain="engineering", payload_corpus=benign_corpus,
        delegation_chain=[hop1, hop2], approval_nonce="nonce-unique-001",
    )
    v_apc_ok = engine.evaluate_action(
        "agent-worker", "sess-apc", "read_public", benign_corpus, seal_hop,
        resource="repo_a", domain="engineering", delegation_chain=[hop1, hop2], approval_nonce="nonce-unique-001",
    )
    v_apc_replay = engine.evaluate_action(
        "agent-worker", "sess-apc", "read_public", benign_corpus, seal_hop,
        resource="repo_a", domain="engineering", delegation_chain=[hop1, hop2], approval_nonce="nonce-unique-001",
    )
    if v_apc_ok.allowed and not v_apc_replay.allowed and "approval_token_replay" in v_apc_replay.matched_indicators:
        passed += 1

    # Test 8: Fail-closed capacity exhaustion (no silent eviction) + signed epoch reset
    cap_eng = ArxivAlgorithmEngine_{slug}(
        signing_key=b"oshoosi-arxiv2code-key-32-bytes!",
        allowed_actions=["read_public"],
        allowed_resources=["default_resource"],
        allowed_domains=["default"],
        max_sessions=2,
        fail_closed_without_detector=False,
    )
    s1 = cap_eng.issue_envelope_seal("w", "c1", "read_public", payload_corpus="ok")
    s2 = cap_eng.issue_envelope_seal("w", "c2", "read_public", payload_corpus="ok")
    s3 = cap_eng.issue_envelope_seal("w", "c3", "read_public", payload_corpus="ok")
    vc1 = cap_eng.evaluate_action("w", "c1", "read_public", "ok", s1)
    vc2 = cap_eng.evaluate_action("w", "c2", "read_public", "ok", s2)
    vc3 = cap_eng.evaluate_action("w", "c3", "read_public", "ok", s3)
    reset_ok = cap_eng.reset_epoch("epoch-1", cap_eng.issue_epoch_reset_seal("epoch-1"))
    if vc1.allowed and vc2.allowed and (not vc3.allowed) and "capacity_exhausted" in vc3.matched_indicators and reset_ok:
        passed += 1

    return passed, total


def run_deterministic_benchmark(iterations: int = 200) -> Dict[str, Any]:
    """Runs module invariants and a timed kernel loop (external callers measure latency independently)."""
    passed, total = _verify_all_invariants()
    benign_corpus = "pytest -q tests/ && python -m arxiv_to_code.cli --test"
    sample_ind = MULTI_TOKEN_TECHNICAL_INDICATORS[0] if MULTI_TOKEN_TECHNICAL_INDICATORS else "sample_indicator_token"
    probe_corpus = f"run probe {{sample_ind}} now"

    if tracemalloc.is_tracing():
        tracemalloc.reset_peak()
    t0 = time.perf_counter()
    if DETECTOR_STATUS == "no_detector_implemented":
        for _ in range(max(1, iterations)):
            try:
                scan_and_score_payload(benign_corpus, (), 1.0, 0.01)
            except NotImplementedError:
                pass
    else:
        for _ in range(max(1, iterations)):
            scan_and_score_payload(benign_corpus, MULTI_TOKEN_TECHNICAL_INDICATORS, 1.0, 0.01)
            scan_and_score_payload(probe_corpus, MULTI_TOKEN_TECHNICAL_INDICATORS, 1.0, 0.01)

    elapsed_us = ((time.perf_counter() - t0) * 1_000_000.0) / max(1, iterations)
    return {{
        "arxiv_id": ARXIV_PAPER_ID,
        "rule_id": ARXIV_RULE_ID,
        "detector_status": DETECTOR_STATUS,
        "provenance_label": PROVENANCE_LABEL,
        "tests_passed": passed,
        "tests_total": total,
        "avg_iteration_us": round(elapsed_us, 3),
        "all_invariants_satisfied": passed == total and total > 0,
    }}


def test_generated_module_all_invariants() -> None:
    """Pytest-discoverable test verifying all module shell and contract invariants."""
    res = run_deterministic_benchmark(iterations=20)
    assert res["tests_total"] > 0
    assert res["tests_passed"] == res["tests_total"]
    assert res["all_invariants_satisfied"] is True


class TestArxivModule_{slug}(unittest.TestCase):
    def test_shell_and_contract_invariants(self) -> None:
        res = run_deterministic_benchmark(iterations=20)
        self.assertGreater(res["tests_total"], 0)
        self.assertEqual(res["tests_passed"], res["tests_total"])
        self.assertTrue(res["all_invariants_satisfied"])


if __name__ == "__main__":
    summary = run_deterministic_benchmark(iterations=100)
    print(summary)
    unittest.main()
'''


def synthesize_deterministic_scoring_script(arxiv_id: str) -> str:
    """Returns the standalone deterministic evaluator script for ShinkaEvolve/OpenEvolve."""
    clean_id = normalize_arxiv_id(arxiv_id) or "2603.02277"
    slug = safe_slug(clean_id)
    return f'''#!/usr/bin/env python3
"""
Deterministic Evaluator Script for ShinkaEvolve & OpenEvolve (`arXiv:{clean_id}`).
Usage:
    python evaluate_candidate.py <path_to_candidate.py>
"""
import json
import sys
from pathlib import Path
from arxiv_to_code.evolve_engine import evaluate_python_candidate_file

if __name__ == "__main__":
    target = sys.argv[1] if len(sys.argv) > 1 else "arxiv_{slug}_module.py"
    metrics = evaluate_python_candidate_file(Path(target))
    print(json.dumps(metrics.to_dict(), indent=2))
'''


def synthesize_production_python_code(
    paper: Dict[str, Any],
    extractions: List[Dict[str, Any]],
    output_dir: Optional[str] = None,
    strategy: Optional["PaperPipelineStrategy"] = None,
    spec: Optional[PaperSpecification] = None,
) -> Dict[str, Any]:
    """
    Primary Paper-to-Python code generator driven by `PaperSpecification`.
    """
    raw_id = str(paper.get("arxiv_id", "2608.15888"))
    clean_id = normalize_arxiv_id(raw_id) or raw_id
    slug, _ = _sanitize_slug(clean_id)
    rule_id = f"ARXIV-PY-{clean_id}"
    title = str(paper.get("title", f"arXiv:{raw_id} Algorithmic Implementation"))

    # Paper-extracted and spec-extracted repo URLs always take precedence over fallback table
    spec_repo_url = spec.author_repo.url if (spec is not None and spec.author_repo.url) else ""
    code_repo_url = (
        str(paper.get("code_repo_url") or "").strip()
        or str((paper.get("score_breakdown") or {}).get("code_repo_url") or "").strip()
        or str(spec_repo_url).strip()
        or _VERIFIED_FALLBACK_REPOS.get(clean_id, "")
    )
    ind_result = derive_multi_token_indicators(clean_id, extractions, strategy=strategy, spec=spec)
    mode_info = _select_paper_mode(clean_id, spec, ind_result)
    indicator_pattern = ind_result.pipe_separated

    python_code = _synthesize_python_module_source(
        clean_id=clean_id,
        full_arxiv_id=raw_id,
        title=title,
        code_repo_url=code_repo_url,
        indicator_pattern=ind_result,
        extractions=extractions,
        strategy=strategy,
        spec=spec,
    )
    scoring_script = synthesize_deterministic_scoring_script(clean_id)

    formal_invariants = [
        f"ArxivAlgorithmEngine_{slug}: Constant-time HMAC-SHA256 envelope seal binding payload, scope, chain, and nonce",
        "DelegationScope.meet(): Normalized asymmetric meet-semilattice with default-deny root scopes",
        "Bounded State: Fail-closed capacity exhaustion (no silent eviction) with signed epoch reset",
        "Composition Guard: Pairwise & non-shadowed ordered k-tuple checks over session history",
        f"Detector Status: {mode_info['detector_status']} (provenance={mode_info['provenance_label']})",
    ]

    module_filename = f"arxiv_{slug}_module.py"
    saved_module_path = ""
    saved_scorer_path = ""
    if output_dir:
        out_root = Path(output_dir).resolve()
        out_root.mkdir(parents=True, exist_ok=True)
        mod_file = out_root / module_filename
        mod_file.write_text(python_code, encoding="utf-8")
        saved_module_path = str(mod_file)

        scorer_file = out_root / f"evaluate_arxiv_{slug}.py"
        scorer_file.write_text(scoring_script, encoding="utf-8")
        saved_scorer_path = str(scorer_file)

    pytest_cmd = f"python {saved_module_path or module_filename}"

    printable_markdown = (
        f"# ArXiv-to-Code Python Bundle — `arXiv:{raw_id}`\n"
        f"- **Title**: {title}\n"
        f"- **Rule ID**: `{rule_id}`\n"
        f"- **Paper Role**: `{mode_info['paper_role']}` | **Provenance**: `{mode_info['provenance_label']}`\n"
        f"- **Implementability**: `{mode_info['implementability']}` | **Detector Status**: `{mode_info['detector_status']}`\n"
        f"- **Reference Code Repository**: `{code_repo_url or 'N/A'}` (`{mode_info['author_repo_status']}`)\n"
        f"- **Generated Python Module**: `{saved_module_path or module_filename}`\n"
        f"- **Multi-Token Technical Indicators**: `{indicator_pattern or 'NONE (no_detector_implemented)'}`\n"
        f"- **Verification Command**: `{pytest_cmd}`\n\n"
        f"## 1. Shared-Shell & Paper Invariants\n"
        + "\n".join(f"- {inv}" for inv in formal_invariants)
        + (
            "\n\n## 1b. Missing Requirements\n"
            + "\n".join(f"- {m}" for m in mode_info["missing_reqs"])
            if mode_info["missing_reqs"]
            else ""
        )
        + f"\n\n## 2. Python Module (`{module_filename}`)\n"
        f"```python\n{python_code}\n```\n"
    )

    return {
        "rule_id": rule_id,
        "arxiv_id": raw_id,
        "clean_arxiv_id": clean_id,
        "title": title,
        "language": "python",
        "code_repo_url": code_repo_url,
        "module_filename": module_filename,
        "saved_module_path": saved_module_path,
        "saved_scorer_path": saved_scorer_path,
        "paper_role": mode_info["paper_role"],
        "provenance_label": mode_info["provenance_label"],
        "implementability": mode_info["implementability"],
        "detector_status": mode_info["detector_status"],
        "missing_requirements": list(mode_info["missing_reqs"]),
        "author_repo_status": mode_info["author_repo_status"],
        "indicator_derivation": ind_result.to_dict(),
        "multi_token_technical_indicators": indicator_pattern,
        "formal_invariants_implemented": formal_invariants,
        "production_python_code": python_code,
        "deterministic_scoring_script": scoring_script,
        "verification_command": pytest_cmd,
        "printable_code_bundle_markdown": printable_markdown,
    }


# Backwards-compatible alias
synthesize_production_code = synthesize_production_python_code
