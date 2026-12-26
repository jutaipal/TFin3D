/* High-throughput C99 Fiber-seq read + MM/ML pileup kernel for TFin3D.
 *
 * Eliminates pysam's per-modification Python tuple allocation (~18M tuples per 14 Mb at 20x,
 * ~180B tuples for 1000x WGS) by parsing raw BAM sequence, CIGAR, MM string, and ML uint8
 * arrays directly in L1-resident C loops.
 *
 * Build: gcc -O3 -march=native -shared -fPIC _fast_mm.c -o _fast_mm.so
 */
#include <stdint.h>
#include <stddef.h>

static inline uint8_t comp_base(uint8_t b) {
    switch (b) {
        case 'A': case 'a': return 'T';
        case 'C': case 'c': return 'G';
        case 'G': case 'g': return 'C';
        case 'T': case 't': return 'A';
        default: return 'N';
    }
}

static inline uint8_t upper_base(uint8_t b) {
    return (b >= 'a' && b <= 'z') ? (uint8_t)(b - 32) : b;
}

/* Accumulate one phased read into tile pileup buffers [0, clen).
 *
 * Arguments:
 *   seq        : ASCII query sequence (reference-oriented, as returned by BAM/pysam)
 *   qlen       : length of seq
 *   is_rev     : 1 if read is reverse-mapped (r.is_reverse), else 0
 *   ref_start  : r.reference_start (0-based)
 *   c0, c1     : tile genomic interval [c0, c1), clen = c1 - c0
 *   cig_ops    : int32 array of CIGAR op codes
 *   cig_lens   : int32 array of CIGAR op lengths
 *   n_cig      : number of CIGAR ops
 *   mm_str     : raw MM/Mm tag ASCII string (NUL-terminated)
 *   ml_arr     : raw ML/Ml uint8 array (may be NULL if ml_len == 0)
 *   ml_len     : length of ml_arr
 *   m6a_thresh : minimum ML threshold (0..255) for calling m6A (default 200)
 *   q_to_r     : caller-provided scratch int32[qlen] buffer (avoids malloc per read!)
 *   base_cnt   : uint32[4 * clen] for this haplotype (row-major [4, clen] -> A,C,G,T)
 *   cov_hp     : uint32[clen]
 *   ma_hp      : uint32[clen]
 *   toma_hp    : uint32[clen]
 *   mc_sum     : float32[clen]
 *   mc_obs     : uint32[clen]
 *   gomc_sum   : float32[clen]
 *   gomc_obs   : uint32[clen]
 *
 * Returns:
 *   number of modification entries parsed (>= 0), or -1 if read does not overlap [c0, c1).
 */
int64_t accumulate_read_c(
    const uint8_t *seq,
    int32_t qlen,
    int32_t is_rev,
    int64_t ref_start,
    int64_t c0,
    int64_t c1,
    const int32_t *cig_ops,
    const int32_t *cig_lens,
    int32_t n_cig,
    const char *mm_str,
    const uint8_t *ml_arr,
    int32_t ml_len,
    int32_t m6a_thresh,
    int32_t *q_to_r,
    uint32_t *base_cnt,
    uint32_t *cov_hp,
    uint32_t *ma_hp,
    uint32_t *toma_hp,
    float *mc_sum,
    uint32_t *mc_obs,
    float *gomc_sum,
    uint32_t *gomc_obs
) {
    if (qlen <= 0 || n_cig <= 0) return -1;
    const int64_t clen = c1 - c0;

    /* Initialize q_to_r to -1 */
    for (int32_t i = 0; i < qlen; ++i) {
        q_to_r[i] = -1;
    }

    /* 1. Walk CIGAR once: populate q_to_r AND immediately accumulate cov_hp + base_cnt! */
    int32_t q_idx = 0;
    int64_t r_idx = ref_start;
    int32_t any_overlap = 0;

    uint32_t *bc_a = base_cnt;
    uint32_t *bc_c = base_cnt + clen;
    uint32_t *bc_g = base_cnt + 2 * clen;
    uint32_t *bc_t = base_cnt + 3 * clen;

    for (int32_t ci = 0; ci < n_cig; ++ci) {
        const int32_t op = cig_ops[ci];
        const int32_t ln = cig_lens[ci];
        if (op == 0 || op == 7 || op == 8) {
            int64_t r_lo = (r_idx > c0) ? r_idx : c0;
            int64_t r_end = r_idx + ln;
            int64_t r_hi = (r_end < c1) ? r_end : c1;
            if (r_hi > r_lo) {
                any_overlap = 1;
                int32_t qi = q_idx + (int32_t)(r_lo - r_idx);
                int32_t rp = (int32_t)(r_lo - c0);
                int32_t count = (int32_t)(r_hi - r_lo);
                for (int32_t k = 0; k < count; ++k, ++qi, ++rp) {
                    q_to_r[qi] = rp;
                    cov_hp[rp] += 1;
                    uint8_t b = seq[qi];
                    if (b == 'A' || b == 'a') bc_a[rp] += 1;
                    else if (b == 'C' || b == 'c') bc_c[rp] += 1;
                    else if (b == 'G' || b == 'g') bc_g[rp] += 1;
                    else if (b == 'T' || b == 't') bc_t[rp] += 1;
                }
            }
            q_idx += ln;
            r_idx = r_end;
        } else if (op == 1 || op == 4) {
            q_idx += ln;
        } else if (op == 2 || op == 3) {
            r_idx += ln;
        }
        if (r_idx >= c1) break;
    }

    if (!any_overlap) return -1;
    if (!mm_str || mm_str[0] == '\0') return 0;

    /* 2. Parse SAMtags MM string & ML uint8 array directly with zero allocations. */
    const float inv255 = 1.0f / 255.0f;
    int32_t ml_pos = 0;
    int64_t total_mods = 0;
    const char *p = mm_str;

    while (*p != '\0') {
        while (*p == ';') ++p;
        if (*p == '\0') break;

        /* Header: <BASE><STRAND><MOD_CODES>[.?] */
        uint8_t mm_base = upper_base((uint8_t)(*p++));
        if (*p != '+' && *p != '-') {
            /* Malformed record: skip to next ';' */
            while (*p && *p != ';') ++p;
            continue;
        }
        ++p; /* skip strand char ('+' or '-') */

        /* Parse modification code(s): either single-letter codes (e.g. 'a', 'm', 'mh') or ChEBI int */
        char mod_codes[16];
        int32_t n_codes = 0;
        if (*p >= '0' && *p <= '9') {
            /* Single numeric ChEBI code -> treat as non-a/m code ('?') consuming 1 ML byte per entry */
            while (*p >= '0' && *p <= '9') ++p;
            mod_codes[0] = '?';
            n_codes = 1;
        } else {
            while (*p && *p != ',' && *p != ';' && *p != '.' && *p != '?') {
                if (n_codes < 16) mod_codes[n_codes++] = *p;
                ++p;
            }
        }
        if (*p == '.' || *p == '?') ++p;

        if (n_codes == 0) {
            while (*p && *p != ';') ++p;
            continue;
        }

        /* Determine which code indices (if any) are 'a' (m6A) or 'm' (5mC) */
        int32_t idx_a = -1;
        int32_t idx_m = -1;
        for (int32_t c = 0; c < n_codes; ++c) {
            if (mod_codes[c] == 'a') idx_a = c;
            else if (mod_codes[c] == 'm') idx_m = c;
        }

        /* Target canonical base in reference-oriented seq */
        uint8_t target_ref = is_rev ? comp_base(mm_base) : mm_base;
        int32_t match_any = (mm_base == 'N');
        int32_t pos = is_rev ? (qlen - 1) : 0;
        int32_t step = is_rev ? -1 : 1;

        while (*p == ',') {
            ++p;
            int32_t delta = 0;
            while (*p >= '0' && *p <= '9') {
                delta = delta * 10 + (*p - '0');
                ++p;
            }

            /* Fast path when neither 'a' nor 'm' is present: just advance ML cursor */
            if (idx_a < 0 && idx_m < 0) {
                ml_pos += n_codes;
                total_mods += n_codes;
                continue;
            }

            /* Skip `delta` occurrences of target_ref in sequenced-molecule direction, then land on next match */
            int32_t skip = delta;
            int32_t qp = -1;
            while (pos >= 0 && pos < qlen) {
                uint8_t sb = upper_base(seq[pos]);
                if (match_any || sb == target_ref) {
                    if (skip == 0) {
                        qp = pos;
                        pos += step;
                        break;
                    }
                    --skip;
                }
                pos += step;
            }

            if (qp >= 0) {
                int32_t rp = q_to_r[qp];
                if (rp >= 0) {
                    uint8_t ref_b = upper_base(seq[qp]);
                    if (idx_a >= 0) {
                        int32_t ml_val = (ml_arr && (ml_pos + idx_a) < ml_len) ? (int32_t)ml_arr[ml_pos + idx_a] : 255;
                        if (ml_val >= m6a_thresh) {
                            if (ref_b == 'A') ma_hp[rp] += 1;
                            else if (ref_b == 'T') toma_hp[rp] += 1;
                        }
                    }
                    if (idx_m >= 0) {
                        int32_t ml_val = (ml_arr && (ml_pos + idx_m) < ml_len) ? (int32_t)ml_arr[ml_pos + idx_m] : 255;
                        float prob = (float)ml_val * inv255;
                        if (ref_b == 'C') {
                            mc_sum[rp] += prob;
                            mc_obs[rp] += 1;
                        } else if (ref_b == 'G') {
                            gomc_sum[rp] += prob;
                            gomc_obs[rp] += 1;
                        }
                    }
                }
            }
            ml_pos += n_codes;
            total_mods += n_codes;
        }
        /* Skip to next record */
        while (*p && *p != ';') ++p;
        if (*p == ';') ++p;
    }

    return total_mods;
}
