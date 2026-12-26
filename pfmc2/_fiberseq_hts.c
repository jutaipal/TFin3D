/* Pure-C99 multi-threaded htslib Fiber-seq diploid allelic-contrast extractor -> flat mmap .fseq.
 *
 * Eliminates ALL Python overhead during BAM/CIGAR/MM/ML reading, pileup, het-SNP calling, and
 * binary packing. Supports:
 *   - Lock-free POSIX pthread work-stealing across 2-Mb tiles (scales cleanly to 64-256 cores).
 *   - Multi-BAM input (`n_bams` BAMs summed directly into each tile pileup — no `samtools merge`
 *     needed for 1000x multi-flowcell datasets!).
 *   - Optional per-worker htslib BGZF thread pool (`bgzf_threads`).
 *   - Zero-copy BAM nibble sequence, raw uint32 CIGAR, and direct MM/ML auxiliary buffer parsing.
 *   - Optional VCF-guided sorted 0-based candidate SNP positions (`cand_sites`).
 *   - Ultra-compact flat mmap-ready `.fseq` output: 32-byte header + 4 * win_len bytes per pair
 *     (1,056 bytes/pair at win_len=256 -> 7.8x smaller than float16; 1.26 GB for 1.2M WGS SNPs!).
 *
 * Linked at runtime against pysam's bundled libchtslib (or system -lhts):
 *   gcc -O3 -march=native -shared -fPIC _fiberseq_hts.c -I<htslib_inc> <libchtslib.so> \
 *       -Wl,-rpath,<pysam_dir> -lpthread -lm -o _fiberseq_hts.so
 */
#include <math.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "htslib/sam.h"

/* BAM 4-bit seq nibble -> {0=A, 1=C, 2=G, 3=T, 4=other/N} */
static const uint8_t BAM_NIB_TO_IDX[16] = {
    4, /* 0: = */
    0, /* 1: A */
    1, /* 2: C */
    4, /* 3: M */
    2, /* 4: G */
    4, /* 5: R */
    4, /* 6: S */
    4, /* 7: V */
    3, /* 8: T */
    4, /* 9: W */
    4, /* 10: Y */
    4, /* 11: H */
    4, /* 12: K */
    4, /* 13: D */
    4, /* 14: B */
    4  /* 15: N */
};

static inline uint8_t char_to_idx(uint8_t c) {
    switch (c) {
        case 'A': case 'a': return 0;
        case 'C': case 'c': return 1;
        case 'G': case 'g': return 2;
        case 'T': case 't': return 3;
        default: return 4;
    }
}

static inline uint8_t comp_idx(uint8_t idx) {
    return (idx < 4) ? (uint8_t)(3 - idx) : 4;
}

static inline uint8_t quant_u8(float x) {
    if (x <= 0.0f) return 0;
    if (x >= 1.0f) return 255;
    int v = (int)(x * 255.0f + 0.5f);
    return (v < 0) ? 0 : ((v > 255) ? 255 : (uint8_t)v);
}

/* 64-byte flat file header at offset 0 of every .fseq file */
typedef struct {
    char     magic[8];       /* "FSEQ0001" */
    uint32_t version;        /* 1 */
    uint32_t win_len;        /* e.g. 256 */
    uint32_t contrast_len;   /* e.g. 100 */
    uint32_t record_bytes;   /* 32 + 4 * win_len (1056 for win_len=256) */
    uint64_t n_records;      /* total pairs in file */
    uint64_t reserved[4];
} FseqFileHeader;

/* 32-byte per-record metadata prefix, followed immediately by:
 *   uint8_t seq1[win_len], mod1[win_len], seq2[win_len], mod2[win_len]
 */
typedef struct __attribute__((packed)) {
    int64_t  coord;
    float    acc100_hp1;
    float    acc100_hp2;
    float    delta_5mc100;
    float    cov_hp1;
    float    cov_hp2;
    uint16_t n_diffs_100;
    uint16_t flags;
} FseqRecMeta;

typedef struct {
    int64_t c0;
    int64_t c1;
    /* Output packed buffer for this tile (deterministic tile-ordered write!) */
    uint8_t *out_buf;
    size_t   out_count;
    size_t   out_cap;
    /* Telemetry */
    int64_t  reads_scanned;
    int64_t  reads_used;
    int64_t  mod_calls;
    int      error;
} TileJob;

typedef struct {
    const char *const *bam_paths;
    int       n_bams;
    const char *chrom;
    int       win_len;
    int       contrast_len;
    int       min_hp_cov;
    double    min_purity;
    double    min_acc;
    int       max_diffs_contrast;
    int       min_spacing;
    int       m6a_ml_thresh;
    int       min_mapq;
    int       max_snps_tile;
    int       bgzf_threads;
    const int64_t *cand_sites;
    int64_t   n_cand_sites;

    TileJob  *jobs;
    int       n_jobs;
    _Atomic int next_job;
} ExtractCtx;

typedef struct {
    const ExtractCtx *ctx;
    int tid;
} WorkerArg;

static int64_t lower_bound_i64(const int64_t *arr, int64_t n, int64_t key) {
    int64_t lo = 0, hi = n;
    while (lo < hi) {
        int64_t mid = lo + ((hi - lo) >> 1);
        if (arr[mid] < key) lo = mid + 1;
        else hi = mid;
    }
    return lo;
}

static int ensure_tile_buf(TileJob *job, size_t rec_bytes) {
    if (job->out_count < job->out_cap) return 0;
    size_t new_cap = (job->out_cap == 0) ? 256 : (job->out_cap * 2);
    uint8_t *nb = (uint8_t *)realloc(job->out_buf, new_cap * rec_bytes);
    if (!nb) return -1;
    job->out_buf = nb;
    job->out_cap = new_cap;
    return 0;
}

static void process_bam_record(
    const bam1_t *b,
    int64_t c0,
    int64_t c1,
    int m6a_thresh,
    int min_mapq,
    int32_t **q_to_r_ptr,
    uint8_t **base_idx_ptr,
    int32_t *base_pos_ptr[4],
    int32_t *scratch_cap,
    uint32_t *base_cnt[2],
    uint32_t *cov_hp[2],
    uint32_t *ma_hp[2],
    uint32_t *toma_hp[2],
    float    *mc_sum[2],
    uint32_t *mc_obs[2],
    float    *gomc_sum[2],
    uint32_t *gomc_obs[2],
    int64_t  *reads_used,
    int64_t  *mod_calls
) {
    const bam1_core_t *core = &b->core;
    if ((core->flag & (BAM_FUNMAP | BAM_FSECONDARY | BAM_FSUPPLEMENTARY)) || core->qual < min_mapq) {
        return;
    }
    const int32_t qlen = core->l_qseq;
    const uint32_t n_cig = core->n_cigar;
    if (qlen <= 0 || n_cig == 0) return;

    /* Fast HP tag lookup directly in b->data */
    uint8_t *hp_aux = bam_aux_get(b, "HP");
    if (!hp_aux) return;
    int64_t hp_val = bam_aux2i(hp_aux);
    if (hp_val != 1 && hp_val != 2) return;

    /* Fast MM/Mm and ML/Ml auxiliary pointer lookup (zero copy!) */
    uint8_t *mm_aux = bam_aux_get(b, "MM");
    uint8_t *ml_aux = NULL;
    if (mm_aux) {
        ml_aux = bam_aux_get(b, "ML");
    } else {
        mm_aux = bam_aux_get(b, "Mm");
        if (!mm_aux) return;
        ml_aux = bam_aux_get(b, "Ml");
    }
    const char *mm_str = bam_aux2Z(mm_aux);
    if (!mm_str || mm_str[0] == '\0') return;

    const uint8_t *ml_arr = NULL;
    int32_t ml_len = 0;
    if (ml_aux && ml_aux[0] == 'B' && ml_aux[1] == 'C') {
        uint32_t ulen = 0;
        memcpy(&ulen, ml_aux + 2, sizeof(uint32_t));
        ml_len = (int32_t)ulen;
        ml_arr = ml_aux + 6;
    }

    if (qlen > *scratch_cap) {
        int32_t nc = qlen * 2;
        if (nc < 65536) nc = 65536;
        int32_t *nq = (int32_t *)realloc(*q_to_r_ptr, (size_t)nc * sizeof(int32_t));
        uint8_t *nb = (uint8_t *)realloc(*base_idx_ptr, (size_t)nc * sizeof(uint8_t));
        if (!nq || !nb) return;
        *q_to_r_ptr = nq;
        *base_idx_ptr = nb;
        for (int k = 0; k < 4; ++k) {
            int32_t *np = (int32_t *)realloc(base_pos_ptr[k], (size_t)nc * sizeof(int32_t));
            if (!np) return;
            base_pos_ptr[k] = np;
        }
        *scratch_cap = nc;
    }
    int32_t *q_to_r = *q_to_r_ptr;
    uint8_t *bidx = *base_idx_ptr;
    int32_t *bp0 = base_pos_ptr[0], *bp1 = base_pos_ptr[1], *bp2 = base_pos_ptr[2], *bp3 = base_pos_ptr[3];

    /* SIMD-vectorized -1 fill for q_to_r */
    memset(q_to_r, 0xFF, (size_t)qlen * sizeof(int32_t));

    /* Single pass over 4-bit BAM nibbles -> bidx[] + O(1) per-base index lists base_pos[0..3]! */
    const uint8_t *bseq = bam_get_seq(b);
    int32_t n_bp[4] = {0, 0, 0, 0};
    int32_t pairs = qlen >> 1;
    for (int32_t j = 0; j < pairs; ++j) {
        uint8_t byte = bseq[j];
        int32_t qi = j << 1;
        uint8_t b0 = BAM_NIB_TO_IDX[byte >> 4];
        uint8_t b1 = BAM_NIB_TO_IDX[byte & 0x0F];
        bidx[qi]     = b0;
        bidx[qi + 1] = b1;
        if (b0 < 4) base_pos_ptr[b0][n_bp[b0]++] = qi;
        if (b1 < 4) base_pos_ptr[b1][n_bp[b1]++] = qi + 1;
    }
    if (qlen & 1) {
        uint8_t bl = BAM_NIB_TO_IDX[bseq[pairs] >> 4];
        bidx[qlen - 1] = bl;
        if (bl < 4) base_pos_ptr[bl][n_bp[bl]++] = qlen - 1;
    }
    (void)bp0; (void)bp1; (void)bp2; (void)bp3;

    const int h = (int)(hp_val - 1);
    const int64_t clen = c1 - c0;
    uint32_t *bc_a = base_cnt[h];
    uint32_t *bc_c = base_cnt[h] + clen;
    uint32_t *bc_g = base_cnt[h] + 2 * clen;
    uint32_t *bc_t = base_cnt[h] + 3 * clen;
    uint32_t *cov  = cov_hp[h];

    /* 1. Walk raw uint32 CIGAR once: populate q_to_r AND accumulate cov_hp + base_cnt */
    const uint32_t *cigar = bam_get_cigar(b);
    int32_t q_idx = 0;
    int64_t r_idx = core->pos;
    int any_overlap = 0;

    for (uint32_t ci = 0; ci < n_cig; ++ci) {
        const uint32_t op = bam_cigar_op(cigar[ci]);
        const int32_t  ln = (int32_t)bam_cigar_oplen(cigar[ci]);
        if (op == BAM_CMATCH || op == BAM_CEQUAL || op == BAM_CDIFF) {
            int64_t r_lo  = (r_idx > c0) ? r_idx : c0;
            int64_t r_end = r_idx + ln;
            int64_t r_hi  = (r_end < c1) ? r_end : c1;
            if (r_hi > r_lo) {
                any_overlap = 1;
                int32_t qi = q_idx + (int32_t)(r_lo - r_idx);
                int32_t rp = (int32_t)(r_lo - c0);
                int32_t cnt = (int32_t)(r_hi - r_lo);
                for (int32_t k = 0; k < cnt; ++k, ++qi, ++rp) {
                    q_to_r[qi] = rp;
                    cov[rp] += 1;
                    uint8_t bi = bidx[qi];
                    if (bi == 0) bc_a[rp] += 1;
                    else if (bi == 1) bc_c[rp] += 1;
                    else if (bi == 2) bc_g[rp] += 1;
                    else if (bi == 3) bc_t[rp] += 1;
                }
            }
            q_idx += ln;
            r_idx = r_end;
        } else if (op == BAM_CINS || op == BAM_CSOFT_CLIP) {
            q_idx += ln;
        } else if (op == BAM_CDEL || op == BAM_CREF_SKIP) {
            r_idx += ln;
        }
        if (r_idx >= c1) break;
    }

    if (!any_overlap) return;
    (*reads_used) += 1;

    /* 2. O(1) branchless MM/ML delta lookup via prebuilt base_pos[target_idx]! */
    const int is_rev = (core->flag & BAM_FREVERSE) ? 1 : 0;
    const float inv255 = 1.0f / 255.0f;
    uint32_t *ma_h   = ma_hp[h];
    uint32_t *toma_h = toma_hp[h];
    float    *mcs_h  = mc_sum[h];
    uint32_t *mco_h  = mc_obs[h];
    float    *gmcs_h = gomc_sum[h];
    uint32_t *gmco_h = gomc_obs[h];

    int32_t ml_pos = 0;
    int64_t n_mods = 0;
    const char *p = mm_str;

    while (*p != '\0') {
        while (*p == ';') ++p;
        if (*p == '\0') break;

        uint8_t mm_ch = (uint8_t)(*p++);
        if (*p != '+' && *p != '-') {
            while (*p && *p != ';') ++p;
            continue;
        }
        ++p; /* skip strand */

        char mod_codes[16];
        int32_t n_codes = 0;
        if (*p >= '0' && *p <= '9') {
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

        int32_t idx_a = -1, idx_m = -1;
        for (int32_t c = 0; c < n_codes; ++c) {
            if (mod_codes[c] == 'a') idx_a = c;
            else if (mod_codes[c] == 'm') idx_m = c;
        }

        uint8_t mm_idx = char_to_idx(mm_ch);
        int match_any = (mm_ch == 'N' || mm_ch == 'n');
        uint8_t target_idx = is_rev ? comp_idx(mm_idx) : mm_idx;
        const int32_t *t_arr = (!match_any && target_idx < 4) ? base_pos_ptr[target_idx] : NULL;
        const int32_t  t_len = (!match_any && target_idx < 4) ? n_bp[target_idx] : qlen;
        int32_t cur_k = is_rev ? (t_len - 1) : 0;
        const int32_t step = is_rev ? -1 : 1;

        while (*p == ',') {
            ++p;
            int32_t delta = 0;
            while (*p >= '0' && *p <= '9') {
                delta = delta * 10 + (*p - '0');
                ++p;
            }
            if (idx_a < 0 && idx_m < 0) {
                ml_pos += n_codes;
                n_mods += n_codes;
                continue;
            }

            /* O(1) direct jump! Zero base-scanning loop! */
            cur_k += step * delta;
            int32_t qp = -1;
            if (cur_k >= 0 && cur_k < t_len) {
                qp = match_any ? cur_k : t_arr[cur_k];
                cur_k += step;
            }

            if (qp >= 0) {
                int32_t rp = q_to_r[qp];
                if (rp >= 0) {
                    uint8_t ref_bi = bidx[qp];
                    if (idx_a >= 0) {
                        int32_t ml_v = (ml_arr && (ml_pos + idx_a) < ml_len) ? (int32_t)ml_arr[ml_pos + idx_a] : 255;
                        if (ml_v >= m6a_thresh) {
                            if (ref_bi == 0) ma_h[rp] += 1;
                            else if (ref_bi == 3) toma_h[rp] += 1;
                        }
                    }
                    if (idx_m >= 0) {
                        int32_t ml_v = (ml_arr && (ml_pos + idx_m) < ml_len) ? (int32_t)ml_arr[ml_pos + idx_m] : 255;
                        float prob = (float)ml_v * inv255;
                        if (ref_bi == 1) {
                            mcs_h[rp] += prob;
                            mco_h[rp] += 1;
                        } else if (ref_bi == 2) {
                            gmcs_h[rp] += prob;
                            gmco_h[rp] += 1;
                        }
                    }
                }
            }
            ml_pos += n_codes;
            n_mods += n_codes;
        }
        while (*p && *p != ';') ++p;
        if (*p == ';') ++p;
    }
    (*mod_calls) += n_mods;
}

static void extract_snps_from_tile(
    const ExtractCtx *ctx,
    TileJob *job,
    uint32_t *base_cnt[2],
    uint32_t *cov_hp[2],
    uint32_t *ma_hp[2],
    uint32_t *toma_hp[2],
    float    *mc_sum[2],
    uint32_t *mc_obs[2],
    float    *gomc_sum[2],
    uint32_t *gomc_obs[2]
) {
    const int64_t c0 = job->c0;
    const int64_t clen = job->c1 - c0;
    const int win_len = ctx->win_len;
    const int half = win_len / 2;
    const int c_half = ctx->contrast_len / 2;
    const int c_start = half - c_half;
    const int c_end   = half + c_half;
    const size_t rec_bytes = sizeof(FseqRecMeta) + (size_t)(4 * win_len);

    uint8_t *dom_tmp[2];
    float   *mod_f[2];
    dom_tmp[0] = (uint8_t *)malloc((size_t)win_len);
    dom_tmp[1] = (uint8_t *)malloc((size_t)win_len);
    mod_f[0]   = (float *)malloc((size_t)win_len * sizeof(float));
    mod_f[1]   = (float *)malloc((size_t)win_len * sizeof(float));
    if (!dom_tmp[0] || !dom_tmp[1] || !mod_f[0] || !mod_f[1]) {
        free(dom_tmp[0]); free(dom_tmp[1]); free(mod_f[0]); free(mod_f[1]);
        job->error = 1;
        return;
    }

    int64_t cand_lo = 0, cand_hi = 0;
    const int use_cand = (ctx->cand_sites != NULL && ctx->n_cand_sites > 0);
    if (use_cand) {
        cand_lo = lower_bound_i64(ctx->cand_sites, ctx->n_cand_sites, c0 + half);
        cand_hi = lower_bound_i64(ctx->cand_sites, ctx->n_cand_sites, job->c1 - half + 1);
    }

    int64_t last_taken = -ctx->min_spacing - 1;
    const int64_t iter_end = use_cand ? cand_hi : (clen - half + 1);
    const int64_t iter_beg = use_cand ? cand_lo : half;

    for (int64_t it = iter_beg; it < iter_end; ++it) {
        if (ctx->max_snps_tile > 0 && (int)job->out_count >= ctx->max_snps_tile) break;
        int64_t p = use_cand ? (ctx->cand_sites[it] - c0) : it;
        if (p < half || p + half > clen) continue;
        if (p - last_taken < ctx->min_spacing) continue;

        /* Fast low-coverage early skip before touching 4x base_cnt rows */
        if ((int)cov_hp[0][p] < ctx->min_hp_cov || (int)cov_hp[1][p] < ctx->min_hp_cov) continue;

        /* Fast het-SNP check at position p (double division matches NumPy float64 exactly!) */
        uint32_t c1_tot = 0, c2_tot = 0;
        uint32_t max1 = 0, max2 = 0;
        int d1 = 0, d2 = 0;
        for (int b = 0; b < 4; ++b) {
            uint32_t v1 = base_cnt[0][(size_t)b * clen + p];
            uint32_t v2 = base_cnt[1][(size_t)b * clen + p];
            c1_tot += v1;
            c2_tot += v2;
            if (v1 > max1) { max1 = v1; d1 = b; }
            if (v2 > max2) { max2 = v2; d2 = b; }
        }
        if (d1 == d2) continue;
        if ((int)c1_tot < ctx->min_hp_cov || (int)c2_tot < ctx->min_hp_cov) continue;
        if ((double)max1 / (double)c1_tot < (double)ctx->min_purity) continue;
        if ((double)max2 / (double)c2_tot < (double)ctx->min_purity) continue;

        /* Check minimum coverage across [p - half, p + half) */
        const int64_t s = p - half;
        int ok_cov = 1;
        for (int i = 0; i < win_len; ++i) {
            if ((int)cov_hp[0][s + i] < ctx->min_hp_cov || (int)cov_hp[1][s + i] < ctx->min_hp_cov) {
                ok_cov = 0;
                break;
            }
        }
        if (!ok_cov) continue;

        /* Build exact haplotype consensus + unified single-channel-per-base modification track */
        float acc_c[2] = {0.0f, 0.0f};
        float mc_c[2]  = {0.0f, 0.0f};
        float cov_mean[2] = {0.0f, 0.0f};

        for (int h = 0; h < 2; ++h) {
            uint32_t *bc0 = base_cnt[h] + s;
            uint32_t *bc1 = base_cnt[h] + clen + s;
            uint32_t *bc2 = base_cnt[h] + 2 * clen + s;
            uint32_t *bc3 = base_cnt[h] + 3 * clen + s;

            for (int i = 0; i < win_len; ++i) {
                uint32_t v0 = bc0[i], v1 = bc1[i], v2 = bc2[i], v3 = bc3[i];
                uint8_t dom = 0;
                uint32_t mx = v0;
                if (v1 > mx) { mx = v1; dom = 1; }
                if (v2 > mx) { mx = v2; dom = 2; }
                if (v3 > mx) { mx = v3; dom = 3; }
                dom_tmp[h][i] = dom;

                float denom = (cov_hp[h][s + i] > 0) ? (float)cov_hp[h][s + i] : 1.0f;
                if (dom == 0) {
                    mod_f[h][i] = (float)ma_hp[h][s + i] / denom;
                } else if (dom == 3) {
                    mod_f[h][i] = (float)toma_hp[h][s + i] / denom;
                } else if (dom == 1) {
                    uint32_t mo = mc_obs[h][s + i];
                    mod_f[h][i] = (mo > 0) ? (mc_sum[h][s + i] / (float)mo) : 0.0f;
                } else {
                    uint32_t go = gomc_obs[h][s + i];
                    mod_f[h][i] = (go > 0) ? (gomc_sum[h][s + i] / (float)go) : 0.0f;
                }
            }

            /* Symmetric CpG fill when one haplotype has single-strand CpG observation */
            for (int i = 0; i < win_len - 1; ++i) {
                if (dom_tmp[h][i] == 1 && dom_tmp[h][i + 1] == 2) {
                    uint32_t mo = mc_obs[h][s + i];
                    uint32_t go = gomc_obs[h][s + i + 1];
                    if (mo > 0 && go == 0) mod_f[h][i + 1] = mod_f[h][i];
                    else if (go > 0 && mo == 0) mod_f[h][i] = mod_f[h][i + 1];
                }
            }

            /* Central contrast window stats (double sum avoids float32 ULP drift at min_acc boundary) */
            double m6a_sum = 0.0, at_cnt = 0.0;
            double mc5_sum = 0.0, cg_cnt = 0.0;
            double cov_s = 0.0;
            for (int i = c_start; i < c_end; ++i) {
                cov_s += (double)cov_hp[h][s + i];
                uint8_t d = dom_tmp[h][i];
                if (d == 0 || d == 3) {
                    m6a_sum += (double)mod_f[h][i];
                    at_cnt += 1.0;
                } else {
                    mc5_sum += (double)mod_f[h][i];
                }
                if (i < win_len - 1 && dom_tmp[h][i] == 1 && dom_tmp[h][i + 1] == 2) {
                    cg_cnt += 1.0;
                }
            }
            acc_c[h] = (at_cnt > 0.0) ? (float)(m6a_sum / at_cnt) : 0.0f;
            mc_c[h]  = (cg_cnt > 0.0) ? (float)(mc5_sum / (2.0 * cg_cnt)) : 0.0f;
            cov_mean[h] = (float)(cov_s / (double)(c_end - c_start));
        }

        double max_acc = ((double)acc_c[0] > (double)acc_c[1]) ? (double)acc_c[0] : (double)acc_c[1];
        if (max_acc < ctx->min_acc) continue;

        int n_diffs = 0;
        for (int i = c_start; i < c_end; ++i) {
            if (dom_tmp[0][i] != dom_tmp[1][i]) n_diffs += 1;
        }
        if (n_diffs > ctx->max_diffs_contrast) continue;

        if (ensure_tile_buf(job, rec_bytes) != 0) {
            job->error = 1;
            break;
        }

        uint8_t *dst = job->out_buf + job->out_count * rec_bytes;
        FseqRecMeta meta;
        meta.coord        = c0 + p;
        meta.acc100_hp1   = acc_c[0];
        meta.acc100_hp2   = acc_c[1];
        meta.delta_5mc100 = mc_c[1] - mc_c[0];
        meta.cov_hp1      = cov_mean[0];
        meta.cov_hp2      = cov_mean[1];
        meta.n_diffs_100  = (uint16_t)n_diffs;
        meta.flags        = 0;
        memcpy(dst, &meta, sizeof(FseqRecMeta));

        uint8_t *p_seq1 = dst + sizeof(FseqRecMeta);
        uint8_t *p_mod1 = p_seq1 + win_len;
        uint8_t *p_seq2 = p_mod1 + win_len;
        uint8_t *p_mod2 = p_seq2 + win_len;
        memcpy(p_seq1, dom_tmp[0], (size_t)win_len);
        memcpy(p_seq2, dom_tmp[1], (size_t)win_len);
        for (int i = 0; i < win_len; ++i) {
            p_mod1[i] = quant_u8(mod_f[0][i]);
            p_mod2[i] = quant_u8(mod_f[1][i]);
        }

        job->out_count += 1;
        last_taken = p;
    }

    free(dom_tmp[0]); free(dom_tmp[1]);
    free(mod_f[0]);   free(mod_f[1]);
}

static void *worker_main(void *arg) {
    WorkerArg *wa = (WorkerArg *)arg;
    ExtractCtx *ctx = (ExtractCtx *)wa->ctx;

    samFile **fps = (samFile **)calloc((size_t)ctx->n_bams, sizeof(samFile *));
    bam_hdr_t **hdrs = (bam_hdr_t **)calloc((size_t)ctx->n_bams, sizeof(bam_hdr_t *));
    hts_idx_t **idxs = (hts_idx_t **)calloc((size_t)ctx->n_bams, sizeof(hts_idx_t *));
    int *tids = (int *)calloc((size_t)ctx->n_bams, sizeof(int));

    int open_ok = 1;
    for (int bi = 0; bi < ctx->n_bams; ++bi) {
        fps[bi] = sam_open(ctx->bam_paths[bi], "r");
        if (!fps[bi]) { open_ok = 0; break; }
        if (ctx->bgzf_threads > 1) {
            hts_set_threads(fps[bi], ctx->bgzf_threads);
        }
        hdrs[bi] = sam_hdr_read(fps[bi]);
        idxs[bi] = sam_index_load(fps[bi], ctx->bam_paths[bi]);
        if (!hdrs[bi] || !idxs[bi]) { open_ok = 0; break; }
        tids[bi] = bam_name2id(hdrs[bi], ctx->chrom);
    }

    bam1_t *b = bam_init1();
    int32_t scratch_cap = 65536;
    int32_t *q_to_r = (int32_t *)malloc((size_t)scratch_cap * sizeof(int32_t));
    uint8_t *bidx   = (uint8_t *)malloc((size_t)scratch_cap * sizeof(uint8_t));
    int32_t *base_pos[4];
    for (int k = 0; k < 4; ++k) {
        base_pos[k] = (int32_t *)malloc((size_t)scratch_cap * sizeof(int32_t));
    }

    /* Reusable per-thread tile pileup arrays (allocated ONCE per thread, zeroed per tile!) */
    int64_t max_clen = 0;
    for (int j = 0; j < ctx->n_jobs; ++j) {
        int64_t cl = ctx->jobs[j].c1 - ctx->jobs[j].c0;
        if (cl > max_clen) max_clen = cl;
    }

    uint32_t *base_cnt[2] = {NULL, NULL};
    uint32_t *cov_hp[2]   = {NULL, NULL};
    uint32_t *ma_hp[2]    = {NULL, NULL};
    uint32_t *toma_hp[2]  = {NULL, NULL};
    float    *mc_sum[2]   = {NULL, NULL};
    uint32_t *mc_obs[2]   = {NULL, NULL};
    float    *gomc_sum[2] = {NULL, NULL};
    uint32_t *gomc_obs[2] = {NULL, NULL};

    if (open_ok && max_clen > 0) {
        for (int h = 0; h < 2; ++h) {
            base_cnt[h] = (uint32_t *)malloc((size_t)(4 * max_clen) * sizeof(uint32_t));
            cov_hp[h]   = (uint32_t *)malloc((size_t)max_clen * sizeof(uint32_t));
            ma_hp[h]    = (uint32_t *)malloc((size_t)max_clen * sizeof(uint32_t));
            toma_hp[h]  = (uint32_t *)malloc((size_t)max_clen * sizeof(uint32_t));
            mc_sum[h]   = (float *)malloc((size_t)max_clen * sizeof(float));
            mc_obs[h]   = (uint32_t *)malloc((size_t)max_clen * sizeof(uint32_t));
            gomc_sum[h] = (float *)malloc((size_t)max_clen * sizeof(float));
            gomc_obs[h] = (uint32_t *)malloc((size_t)max_clen * sizeof(uint32_t));
        }

        while (1) {
            int j = atomic_fetch_add(&ctx->next_job, 1);
            if (j >= ctx->n_jobs) break;

            TileJob *job = &ctx->jobs[j];
            const int64_t clen = job->c1 - job->c0;

            for (int h = 0; h < 2; ++h) {
                memset(base_cnt[h], 0, (size_t)(4 * clen) * sizeof(uint32_t));
                memset(cov_hp[h],   0, (size_t)clen * sizeof(uint32_t));
                memset(ma_hp[h],    0, (size_t)clen * sizeof(uint32_t));
                memset(toma_hp[h],  0, (size_t)clen * sizeof(uint32_t));
                memset(mc_sum[h],   0, (size_t)clen * sizeof(float));
                memset(mc_obs[h],   0, (size_t)clen * sizeof(uint32_t));
                memset(gomc_sum[h], 0, (size_t)clen * sizeof(float));
                memset(gomc_obs[h], 0, (size_t)clen * sizeof(uint32_t));
            }

            /* Sum ALL input BAMs directly into this tile's pileup (zero samtools merge!) */
            for (int bi = 0; bi < ctx->n_bams; ++bi) {
                if (tids[bi] < 0) continue;
                hts_itr_t *itr = sam_itr_queryi(idxs[bi], tids[bi], job->c0, job->c1);
                if (!itr) continue;
                while (sam_itr_next(fps[bi], itr, b) >= 0) {
                    job->reads_scanned += 1;
                    process_bam_record(
                        b, job->c0, job->c1,
                        ctx->m6a_ml_thresh, ctx->min_mapq,
                        &q_to_r, &bidx, base_pos, &scratch_cap,
                        base_cnt, cov_hp, ma_hp, toma_hp,
                        mc_sum, mc_obs, gomc_sum, gomc_obs,
                        &job->reads_used, &job->mod_calls
                    );
                }
                hts_itr_destroy(itr);
            }

            extract_snps_from_tile(
                ctx, job, base_cnt, cov_hp, ma_hp, toma_hp,
                mc_sum, mc_obs, gomc_sum, gomc_obs
            );
        }
    }

    for (int h = 0; h < 2; ++h) {
        free(base_cnt[h]); free(cov_hp[h]); free(ma_hp[h]); free(toma_hp[h]);
        free(mc_sum[h]); free(mc_obs[h]); free(gomc_sum[h]); free(gomc_obs[h]);
    }
    for (int k = 0; k < 4; ++k) free(base_pos[k]);
    free(q_to_r);
    free(bidx);
    bam_destroy1(b);
    for (int bi = 0; bi < ctx->n_bams; ++bi) {
        if (idxs[bi]) hts_idx_destroy(idxs[bi]);
        if (hdrs[bi]) bam_hdr_destroy(hdrs[bi]);
        if (fps[bi])  sam_close(fps[bi]);
    }
    free(fps); free(hdrs); free(idxs); free(tids);
    return NULL;
}

typedef struct {
    int64_t n_snps;
    int64_t reads_scanned;
    int64_t reads_used;
    int64_t mod_calls;
    int32_t n_tiles;
    int32_t status;
} ExtractSummary;

/* Main C entry point: extract `[reg_start, reg_end)` across `n_bams` in parallel -> flat `.fseq`. */
int extract_region_to_fseq_c(
    const char *const *bam_paths,
    int32_t n_bams,
    const char *chrom,
    int64_t reg_start,
    int64_t reg_end,
    int64_t chunk_bp,
    int32_t n_threads,
    int32_t bgzf_threads,
    int32_t win_len,
    int32_t contrast_len,
    int32_t min_hp_cov,
    double  min_purity,
    double  min_acc,
    int32_t max_diffs_contrast,
    int32_t min_spacing,
    int32_t m6a_ml_thresh,
    int32_t min_mapq,
    int32_t max_snps_tile,
    const int64_t *cand_sites,
    int64_t n_cand_sites,
    const char *out_fseq_path,
    ExtractSummary *out_summary
) {
    memset(out_summary, 0, sizeof(ExtractSummary));
    if (n_bams <= 0 || reg_end <= reg_start || chunk_bp <= 0) {
        out_summary->status = -1;
        return -1;
    }
    if (n_threads < 1) n_threads = 1;

    int max_jobs = (int)((reg_end - reg_start + chunk_bp - 1) / chunk_bp);
    TileJob *jobs = (TileJob *)calloc((size_t)max_jobs, sizeof(TileJob));
    if (!jobs) { out_summary->status = -2; return -2; }

    int n_jobs = 0;
    for (int64_t c0 = reg_start; c0 < reg_end; c0 += chunk_bp) {
        int64_t c1 = (c0 + chunk_bp < reg_end) ? (c0 + chunk_bp) : reg_end;
        if (cand_sites && n_cand_sites > 0) {
            int64_t lo = lower_bound_i64(cand_sites, n_cand_sites, c0);
            int64_t hi = lower_bound_i64(cand_sites, n_cand_sites, c1);
            if (hi <= lo) continue;
        }
        jobs[n_jobs].c0 = c0;
        jobs[n_jobs].c1 = c1;
        n_jobs += 1;
    }

    ExtractCtx ctx;
    memset(&ctx, 0, sizeof(ctx));
    ctx.bam_paths          = bam_paths;
    ctx.n_bams             = n_bams;
    ctx.chrom              = chrom;
    ctx.win_len            = win_len;
    ctx.contrast_len       = contrast_len;
    ctx.min_hp_cov         = min_hp_cov;
    ctx.min_purity         = min_purity;
    ctx.min_acc            = min_acc;
    ctx.max_diffs_contrast = max_diffs_contrast;
    ctx.min_spacing        = min_spacing;
    ctx.m6a_ml_thresh      = m6a_ml_thresh;
    ctx.min_mapq           = min_mapq;
    ctx.max_snps_tile      = max_snps_tile;
    ctx.bgzf_threads       = bgzf_threads;
    ctx.cand_sites         = cand_sites;
    ctx.n_cand_sites       = n_cand_sites;
    ctx.jobs               = jobs;
    ctx.n_jobs             = n_jobs;
    atomic_init(&ctx.next_job, 0);

    int actual_threads = (n_threads < n_jobs) ? n_threads : n_jobs;
    if (actual_threads < 1) actual_threads = 1;

    pthread_t *ths = (pthread_t *)calloc((size_t)actual_threads, sizeof(pthread_t));
    WorkerArg *args = (WorkerArg *)calloc((size_t)actual_threads, sizeof(WorkerArg));
    for (int t = 0; t < actual_threads; ++t) {
        args[t].ctx = &ctx;
        args[t].tid = t;
        pthread_create(&ths[t], NULL, worker_main, &args[t]);
    }
    for (int t = 0; t < actual_threads; ++t) {
        pthread_join(ths[t], NULL);
    }
    free(ths);
    free(args);

    /* Aggregate telemetry & write deterministic flat mmap .fseq file in one streaming pass */
    const size_t rec_bytes = sizeof(FseqRecMeta) + (size_t)(4 * win_len);
    uint64_t total_snps = 0;
    int any_err = 0;
    for (int j = 0; j < n_jobs; ++j) {
        total_snps += (uint64_t)jobs[j].out_count;
        out_summary->reads_scanned += jobs[j].reads_scanned;
        out_summary->reads_used    += jobs[j].reads_used;
        out_summary->mod_calls     += jobs[j].mod_calls;
        if (jobs[j].error) any_err = 1;
    }

    FILE *ofp = fopen(out_fseq_path, "wb");
    if (!ofp) {
        any_err = 1;
    } else {
        FseqFileHeader hdr;
        memset(&hdr, 0, sizeof(hdr));
        memcpy(hdr.magic, "FSEQ0001", 8);
        hdr.version      = 1;
        hdr.win_len      = (uint32_t)win_len;
        hdr.contrast_len = (uint32_t)contrast_len;
        hdr.record_bytes = (uint32_t)rec_bytes;
        hdr.n_records    = total_snps;
        if (fwrite(&hdr, sizeof(hdr), 1, ofp) != 1) any_err = 1;
        for (int j = 0; j < n_jobs && !any_err; ++j) {
            if (jobs[j].out_count > 0) {
                if (fwrite(jobs[j].out_buf, rec_bytes, jobs[j].out_count, ofp) != jobs[j].out_count) {
                    any_err = 1;
                }
            }
        }
        fclose(ofp);
    }

    for (int j = 0; j < n_jobs; ++j) {
        free(jobs[j].out_buf);
    }
    free(jobs);

    out_summary->n_snps  = (int64_t)total_snps;
    out_summary->n_tiles = n_jobs;
    out_summary->status  = any_err ? -3 : 0;
    return out_summary->status;
}
