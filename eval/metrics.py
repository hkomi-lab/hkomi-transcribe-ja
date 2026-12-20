from dataclasses import dataclass
import re
import unicodedata

PUNCT_RE = re.compile(
    r"[\s\u3000"
    r"\.,!?;:\"'`~^@#$%&*+=|\\/<>(){}\[\]_\-–—…"
    r"。、．，！？；：・…「」『』（）［］【】〈〉《》〔〕｛｝～〜＂＇｀]+"
)


@dataclass(frozen=True)
class CerBreakdown:
    cer: float
    sub_rate: float
    del_rate: float
    ins_rate: float
    substitutions: int
    deletions: int
    insertions: int
    ref_chars: int
    empty_hyps: int
    per_utt_cer: list[float]


@dataclass(frozen=True)
class TimestampDriftSummary:
    aligned_utts: int
    total_utts: int
    matched_words: int
    unaligned_words: int
    alignment_errors: int
    start_mae_ms: float
    end_mae_ms: float
    mean_mae_ms: float
    p95_mae_ms: float


def norm_ja(text: str, strip_punct: bool = True) -> str:
    normalized = unicodedata.normalize("NFKC", text or "").lower()
    if strip_punct:
        return PUNCT_RE.sub("", normalized)
    return re.sub(r"[\s\u3000]+", "", normalized)


def lev_sdi(ref: str, hyp: str) -> tuple[int, int, int]:
    n, m = len(ref), len(hyp)
    if n == 0:
        return 0, 0, m
    if m == 0:
        return 0, n, 0
    dp = list(range(m + 1))
    ops = [(0, 0, j) for j in range(m + 1)]
    for i in range(1, n + 1):
        rc = ref[i - 1]
        prev_d = dp[0]
        prev_o = ops[0]
        dp[0] = i
        ops[0] = (0, i, 0)
        for j in range(1, m + 1):
            cur_d = dp[j]
            cur_o = ops[j]
            if rc == hyp[j - 1]:
                best_d = prev_d
                best_o = prev_o
            else:
                sub_d = prev_d + 1
                del_d = cur_d + 1
                ins_d = dp[j - 1] + 1
                if sub_d <= del_d and sub_d <= ins_d:
                    best_d = sub_d
                    best_o = (prev_o[0] + 1, prev_o[1], prev_o[2])
                elif del_d <= ins_d:
                    best_d = del_d
                    best_o = (cur_o[0], cur_o[1] + 1, cur_o[2])
                else:
                    best_d = ins_d
                    best_o = (ops[j - 1][0], ops[j - 1][1], ops[j - 1][2] + 1)
            prev_d = cur_d
            prev_o = cur_o
            dp[j] = best_d
            ops[j] = best_o
    return ops[m]


def compute_cer_breakdown(
    refs: list[str], hyps: list[str], strip_punct: bool = True
) -> CerBreakdown:
    if len(refs) != len(hyps):
        raise ValueError(f"Mismatched lengths: {len(refs)} vs {len(hyps)}")
    total_s = total_d = total_i = total_n = 0
    empty_hyps = 0
    per_utt: list[float] = []
    for ref, hyp in zip(refs, hyps):
        rn = norm_ja(ref, strip_punct=strip_punct)
        hn = norm_ja(hyp, strip_punct=strip_punct)
        if not hn:
            empty_hyps += 1
        s, d, ins = lev_sdi(rn, hn)
        total_s += s
        total_d += d
        total_i += ins
        total_n += len(rn)
        per_utt.append((s + d + ins) / max(len(rn), 1))
    denom = max(total_n, 1)
    return CerBreakdown(
        cer=100.0 * (total_s + total_d + total_i) / denom,
        sub_rate=100.0 * total_s / denom,
        del_rate=100.0 * total_d / denom,
        ins_rate=100.0 * total_i / denom,
        substitutions=total_s,
        deletions=total_d,
        insertions=total_i,
        ref_chars=total_n,
        empty_hyps=empty_hyps,
        per_utt_cer=per_utt,
    )


def compute_timestamp_drift(
    reference_alignments: list[dict], candidate_alignments: list[dict]
) -> TimestampDriftSummary:
    if len(reference_alignments) != len(candidate_alignments):
        raise ValueError(
            f"Mismatched alignment counts: {len(reference_alignments)} vs {len(candidate_alignments)}"
        )
    start_errs_ms: list[float] = []
    end_errs_ms: list[float] = []
    all_errs_ms: list[float] = []
    aligned_utts = 0
    unaligned_words = 0
    alignment_errors = 0
    for ref_item, cand_item in zip(reference_alignments, candidate_alignments):
        unaligned_words += len(cand_item.get("unaligned_words", []))
        if cand_item.get("alignment_error"):
            alignment_errors += 1
        ref_chunks = ref_item.get("chunks", [])
        cand_chunks = cand_item.get("chunks", [])
        if not ref_chunks or not cand_chunks or len(ref_chunks) != len(cand_chunks):
            continue
        utt_matched = True
        utt_starts: list[float] = []
        utt_ends: list[float] = []
        for rc, cc in zip(ref_chunks, cand_chunks):
            if rc["text"] != cc["text"]:
                utt_matched = False
                break
            rs, re_ = rc["timestamp"]
            cs, ce = cc["timestamp"]
            utt_starts.append(abs(cs - rs) * 1000.0)
            utt_ends.append(abs(ce - re_) * 1000.0)
        if utt_matched and utt_starts:
            aligned_utts += 1
            start_errs_ms.extend(utt_starts)
            end_errs_ms.extend(utt_ends)
            all_errs_ms.extend(utt_starts)
            all_errs_ms.extend(utt_ends)
    if not all_errs_ms:
        return TimestampDriftSummary(
            aligned_utts=0,
            total_utts=len(candidate_alignments),
            matched_words=0,
            unaligned_words=unaligned_words,
            alignment_errors=alignment_errors,
            start_mae_ms=float("nan"),
            end_mae_ms=float("nan"),
            mean_mae_ms=float("nan"),
            p95_mae_ms=float("nan"),
        )
    sorted_errs = sorted(all_errs_ms)
    p95_idx = min(len(sorted_errs) - 1, int(0.95 * (len(sorted_errs) - 1)))
    return TimestampDriftSummary(
        aligned_utts=aligned_utts,
        total_utts=len(candidate_alignments),
        matched_words=len(start_errs_ms),
        unaligned_words=unaligned_words,
        alignment_errors=alignment_errors,
        start_mae_ms=sum(start_errs_ms) / len(start_errs_ms),
        end_mae_ms=sum(end_errs_ms) / len(end_errs_ms),
        mean_mae_ms=sum(all_errs_ms) / len(all_errs_ms),
        p95_mae_ms=sorted_errs[p95_idx],
    )
