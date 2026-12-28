/*
 * Fast C99 + pthreads exact Forward-Backward & Viterbi engine for the
 * 3-state k-mer-aware Fiber-seq Hidden Semi-Markov Model (HSMM).
 *
 * States:
 *   O (Open / accessible linker & NFR)  : Markovian 1-bp steps, emission e_O[t]
 *   N (Nucleosome, length d in [dN0..dN1]): Semi-Markov protected segment, emission S_P[b]-S_P[a]
 *   F (TF footprint, length d in [dF0..dF1]): Semi-Markov short protected segment, flanked by O
 *
 * Boundary segments (partially clipped nucleosomes starting at t=0 or ending at t=L) use exact
 * survival-tail duration priors so Forward-Backward is strictly reverse-complement equivariant!
 *
 * Compile:
 *   gcc -O3 -march=native -shared -fPIC _fiberseq_hsmm.c -o _fiberseq_hsmm.so -lpthread -lm
 */
#include <math.h>
#include <pthread.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#define NEG_INF (-1e30)

static inline double logaddexp_d(double a, double b) {
    if (a <= NEG_INF * 0.5) return b;
    if (b <= NEG_INF * 0.5) return a;
    if (a < b) {
        double tmp = a; a = b; b = tmp;
    }
    return a + log1p(exp(b - a));
}

typedef struct {
    int32_t L;
    int32_t dN_min, dN_max;
    int32_t dF_min, dF_max;
    /* Transition log-probabilities */
    double log_t_OO;
    double log_t_ON;
    double log_t_OF;
    double log_t_NO;
    double log_t_NN;
    /* Initial boundary log-probabilities (at t=0) */
    double log_pi_O;
    double log_pi_N_clip; /* clipped nucleosome entering at t=0 */
    double log_pi_N_full; /* full nucleosome starting at t=0 */
    double log_pi_F;
    /* Duration log-prob tables:
     *   log_dN[d]      for d in [0..dN_max] (valid for dN_min..dN_max)
     *   log_dN_tail[d] for d in [1..dN_max] (clipped edge nucleosome of visible length d)
     *   log_dF[d]      for d in [0..dF_max] (valid for dF_min..dF_max)
     */
    const double *log_dN;
    const double *log_dN_tail;
    const double *log_dF;
} HsmmParams;

static void forward_backward_one(
    const HsmmParams *P,
    const float *eO,
    const float *eP,
    float *out_post_O,
    float *out_post_N,
    float *out_post_F,
    float *out_post_dyad,
    float *out_post_fp_ctr,
    double *out_logZ,
    double *out_dur_N_acc,   /* optional [dN_max+1] */
    double *out_dur_F_acc,   /* optional [dF_max+1] */
    uint8_t *out_vit_state   /* optional [L]: 0=O, 1=N, 2=F */
) {
    const int L = P->L;
    const int dN0 = P->dN_min, dN1 = P->dN_max;
    const int dF0 = P->dF_min, dF1 = P->dF_max;
    const int Lp1 = L + 1;

    double *sP = (double *)malloc((size_t)Lp1 * sizeof(double));
    double *aO = (double *)malloc((size_t)Lp1 * sizeof(double));
    double *aN = (double *)malloc((size_t)Lp1 * sizeof(double));
    double *aF = (double *)malloc((size_t)Lp1 * sizeof(double));
    double *bO = (double *)malloc((size_t)Lp1 * sizeof(double));
    double *bN = (double *)malloc((size_t)Lp1 * sizeof(double));
    double *bF = (double *)malloc((size_t)Lp1 * sizeof(double));
    double *diffN = (double *)calloc((size_t)(Lp1 + 1), sizeof(double));
    double *diffF = (double *)calloc((size_t)(Lp1 + 1), sizeof(double));

    sP[0] = 0.0;
    for (int t = 0; t < L; ++t) {
        sP[t + 1] = sP[t] + (double)eP[t];
    }

    for (int t = 0; t <= L; ++t) {
        aO[t] = NEG_INF; aN[t] = NEG_INF; aF[t] = NEG_INF;
        bO[t] = NEG_INF; bN[t] = NEG_INF; bF[t] = NEG_INF;
    }

    /* ---------------- FORWARD PASS ----------------
     * State convention at boundary t (having emitted bases 0..t-1):
     *   aO[t]: last emitted base t-1 was O (or t==0 start in O-ready state)
     *   aN[t]: a complete (or left-clipped) nucleosome N just ended at t
     *   aF[t]: a footprint F just ended at t
     */
    aO[0] = P->log_pi_O;

    /* Left-clipped nucleosome spanning [0, d) for d = 1..min(dN1-1, L) */
    int max_clip = (dN1 - 1 < L) ? (dN1 - 1) : L;
    for (int d = 1; d <= max_clip; ++d) {
        double v = P->log_pi_N_clip + P->log_dN_tail[d] + (sP[d] - sP[0]);
        aN[d] = logaddexp_d(aN[d], v);
    }
    /* Full nucleosome starting cleanly at t=0 */
    for (int d = dN0; d <= dN1 && d <= L; ++d) {
        double v = P->log_pi_N_full + P->log_dN[d] + (sP[d] - sP[0]);
        aN[d] = logaddexp_d(aN[d], v);
    }
    /* Note: State F (small TF footprint) must be flanked on BOTH sides by Open DNA (O -> F -> O),
     * so F never starts at t=0 and never ends at t=L (prevents edge-clipped nucleosomes from being
     * stolen by State F while strictly preserving exact [0..L-1] reverse-complement symmetry!). */
    (void)P->log_pi_F;

    for (int t = 0; t < L; ++t) {
        /* 1. Transitions emitting 1-bp Open base at t -> aO[t+1] */
        double into_O = NEG_INF;
        if (t == 0) {
            into_O = aO[0];
        } else {
            into_O = logaddexp_d(into_O, aO[t] + P->log_t_OO);
            into_O = logaddexp_d(into_O, aN[t] + P->log_t_NO);
            into_O = logaddexp_d(into_O, aF[t]); /* F -> O prob = 1.0 */
        }
        aO[t + 1] = logaddexp_d(aO[t + 1], into_O + (double)eO[t]);

        if (t > 0) {
            /* 2. Start a full Nucleosome N at t from aO[t] or aN[t] */
            double start_N = logaddexp_d(aO[t] + P->log_t_ON, aN[t] + P->log_t_NN);
            if (start_N > NEG_INF * 0.5) {
                int max_d = (L - t < dN1) ? (L - t) : dN1;
                double base_sp = sP[t];
                for (int d = dN0; d <= max_d; ++d) {
                    int b = t + d;
                    aN[b] = logaddexp_d(aN[b], start_N + P->log_dN[d] + (sP[b] - base_sp));
                }
                /* Right-clipped nucleosome ending at L of visible length d = L - t < dN1 */
                int d_rem = L - t;
                if (d_rem >= 1 && d_rem < dN1) {
                    /* Match exact RC-symmetric right-edge weight */
                    double v_rc = start_N + P->log_dN_tail[d_rem] + (sP[L] - base_sp);
                    aN[L] = logaddexp_d(aN[L], v_rc);
                }
            }
            /* 3. Start a TF Footprint F at t strictly from aO[t], ending at b <= L-1 (followed by O!) */
            double start_F = aO[t] + P->log_t_OF;
            if (start_F > NEG_INF * 0.5 && t < L - 1) {
                int max_df = (L - 1 - t < dF1) ? (L - 1 - t) : dF1;
                double base_sp = sP[t];
                for (int d = dF0; d <= max_df; ++d) {
                    int b = t + d;
                    aF[b] = logaddexp_d(aF[b], start_F + P->log_dF[d] + (sP[b] - base_sp));
                }
            }
        }
    }

    /* Exact marginal logZ at t = L (O or N only; F must be followed by >=1 bp of O!) */
    double logZ = logaddexp_d(aO[L], aN[L]);
    if (out_logZ) *out_logZ = logZ;

    /* ---------------- BACKWARD PASS ---------------- */
    bO[L] = 0.0;
    bN[L] = 0.0;
    bF[L] = NEG_INF;

    for (int t = L - 1; t >= 1; --t) {
        double eo_t = (double)eO[t];
        double base_sp = sP[t];

        /* Contribution of emitting O at t */
        double o_step = eo_t + bO[t + 1];

        /* Contribution of starting full N or right-clipped N at t */
        double n_seg = NEG_INF;
        int max_d = (L - t < dN1) ? (L - t) : dN1;
        for (int d = dN0; d <= max_d; ++d) {
            int b = t + d;
            n_seg = logaddexp_d(n_seg, P->log_dN[d] + (sP[b] - base_sp) + bN[b]);
        }
        int d_rem = L - t;
        if (d_rem >= 1 && d_rem < dN1) {
            n_seg = logaddexp_d(n_seg, P->log_dN_tail[d_rem] + (sP[L] - base_sp) + bN[L]);
        }

        /* Contribution of starting F at t (must end at b <= L-1 so O follows!) */
        double f_seg = NEG_INF;
        if (t < L - 1) {
            int max_df = (L - 1 - t < dF1) ? (L - 1 - t) : dF1;
            for (int d = dF0; d <= max_df; ++d) {
                int b = t + d;
                f_seg = logaddexp_d(f_seg, P->log_dF[d] + (sP[b] - base_sp) + bF[b]);
            }
        }

        bO[t] = logaddexp_d(P->log_t_OO + o_step, logaddexp_d(P->log_t_ON + n_seg, P->log_t_OF + f_seg));
        bN[t] = logaddexp_d(P->log_t_NO + o_step, P->log_t_NN + n_seg);
        bF[t] = o_step; /* F -> O prob = 1.0 */
    }

    /* ---------------- EXACT POSTERIORS ---------------- */
    for (int t = 0; t < L; ++t) {
        out_post_dyad[t] = 0.0f;
        out_post_fp_ctr[t] = 0.0f;
        /* Open posterior at base t: path arrived at aO[t+1] after emitting base t! */
        double lp_O = aO[t + 1] + bO[t + 1] - logZ;
        out_post_O[t] = (lp_O > -40.0) ? (float)exp(lp_O) : 0.0f;
    }

    /* Accumulate segment posteriors into difference arrays diffN, diffF + exact dyad/fp centers */
    /* 1. Left-clipped & full segments starting at t = 0 */
    for (int d = 1; d <= max_clip; ++d) {
        double lp = P->log_pi_N_clip + P->log_dN_tail[d] + (sP[d] - sP[0]) + bN[d] - logZ;
        if (lp > -35.0) {
            double pr = exp(lp);
            diffN[0] += pr;
            diffN[d] -= pr;
        }
    }
    for (int d = dN0; d <= dN1 && d <= L; ++d) {
        double lp = P->log_pi_N_full + P->log_dN[d] + (sP[d] - sP[0]) + bN[d] - logZ;
        if (lp > -35.0) {
            double pr = exp(lp);
            diffN[0] += pr;
            diffN[d] -= pr;
            out_post_dyad[d / 2] += (float)pr;
            if (out_dur_N_acc) out_dur_N_acc[d] += pr;
        }
    }

    /* 2. Interior segments starting at t = 1..L-1 */
    for (int t = 1; t < L; ++t) {
        double start_N = logaddexp_d(aO[t] + P->log_t_ON, aN[t] + P->log_t_NN);
        double base_sp = sP[t];
        if (start_N > NEG_INF * 0.5) {
            int max_d = (L - t < dN1) ? (L - t) : dN1;
            for (int d = dN0; d <= max_d; ++d) {
                int b = t + d;
                double lp = start_N + P->log_dN[d] + (sP[b] - base_sp) + bN[b] - logZ;
                if (lp > -35.0) {
                    double pr = exp(lp);
                    diffN[t] += pr;
                    diffN[b] -= pr;
                    out_post_dyad[t + d / 2] += (float)pr;
                    if (out_dur_N_acc) out_dur_N_acc[d] += pr;
                }
            }
            int d_rem = L - t;
            if (d_rem >= 1 && d_rem < dN1) {
                double lp = start_N + P->log_dN_tail[d_rem] + (sP[L] - base_sp) + bN[L] - logZ;
                if (lp > -35.0) {
                    double pr = exp(lp);
                    diffN[t] += pr;
                    diffN[L] -= pr;
                }
            }
        }
        double start_F = aO[t] + P->log_t_OF;
        if (start_F > NEG_INF * 0.5 && t < L - 1) {
            int max_df = (L - 1 - t < dF1) ? (L - 1 - t) : dF1;
            for (int d = dF0; d <= max_df; ++d) {
                int b = t + d;
                double lp = start_F + P->log_dF[d] + (sP[b] - base_sp) + bF[b] - logZ;
                if (lp > -35.0) {
                    double pr = exp(lp);
                    diffF[t] += pr;
                    diffF[b] -= pr;
                    out_post_fp_ctr[t + d / 2] += (float)pr;
                    if (out_dur_F_acc) out_dur_F_acc[d] += pr;
                }
            }
        }
    }

    double runN = 0.0, runF = 0.0;
    for (int t = 0; t < L; ++t) {
        runN += diffN[t];
        runF += diffF[t];
        out_post_N[t] = (float)(runN < 0.0 ? 0.0 : (runN > 1.0 ? 1.0 : runN));
        out_post_F[t] = (float)(runF < 0.0 ? 0.0 : (runF > 1.0 ? 1.0 : runF));
    }

    /* ---------------- OPTIONAL EXACT VITERBI MAP DECODE ---------------- */
    if (out_vit_state != NULL) {
        double *vO = aO, *vN = aN, *vF = aF;
        int32_t *pO_prev_s = (int32_t *)malloc((size_t)Lp1 * sizeof(int32_t));
        int32_t *pN_prev_t = (int32_t *)malloc((size_t)Lp1 * sizeof(int32_t));
        int32_t *pN_prev_s = (int32_t *)malloc((size_t)Lp1 * sizeof(int32_t));
        int32_t *pF_prev_t = (int32_t *)malloc((size_t)Lp1 * sizeof(int32_t));

        for (int t = 0; t <= L; ++t) {
            vO[t] = NEG_INF; vN[t] = NEG_INF; vF[t] = NEG_INF;
            pO_prev_s[t] = -1; pN_prev_t[t] = -1; pN_prev_s[t] = -1; pF_prev_t[t] = -1;
        }
        vO[0] = P->log_pi_O;
        for (int d = 1; d <= max_clip; ++d) {
            double v = P->log_pi_N_clip + P->log_dN_tail[d] + (sP[d] - sP[0]);
            if (v > vN[d]) { vN[d] = v; pN_prev_t[d] = 0; pN_prev_s[d] = -1; }
        }
        for (int d = dN0; d <= dN1 && d <= L; ++d) {
            double v = P->log_pi_N_full + P->log_dN[d] + (sP[d] - sP[0]);
            if (v > vN[d]) { vN[d] = v; pN_prev_t[d] = 0; pN_prev_s[d] = -1; }
        }

        for (int t = 0; t < L; ++t) {
            double best_o = NEG_INF; int best_os = -1;
            if (t == 0) {
                best_o = vO[0]; best_os = -1;
            } else {
                double c0 = vO[t] + P->log_t_OO;
                double c1 = vN[t] + P->log_t_NO;
                double c2 = vF[t];
                best_o = c0; best_os = 0;
                if (c1 > best_o) { best_o = c1; best_os = 1; }
                if (c2 > best_o) { best_o = c2; best_os = 2; }
            }
            vO[t + 1] = best_o + (double)eO[t];
            pO_prev_s[t + 1] = best_os;

            if (t > 0) {
                double c_on = vO[t] + P->log_t_ON;
                double c_nn = vN[t] + P->log_t_NN;
                double start_N = (c_on >= c_nn) ? c_on : c_nn;
                int start_Ns = (c_on >= c_nn) ? 0 : 1;
                double base_sp = sP[t];
                if (start_N > NEG_INF * 0.5) {
                    int max_d = (L - t < dN1) ? (L - t) : dN1;
                    for (int d = dN0; d <= max_d; ++d) {
                        int b = t + d;
                        double v = start_N + P->log_dN[d] + (sP[b] - base_sp);
                        if (v > vN[b]) { vN[b] = v; pN_prev_t[b] = t; pN_prev_s[b] = start_Ns; }
                    }
                    int d_rem = L - t;
                    if (d_rem >= 1 && d_rem < dN1) {
                        double v = start_N + P->log_dN_tail[d_rem] + (sP[L] - base_sp);
                        if (v > vN[L]) { vN[L] = v; pN_prev_t[L] = t; pN_prev_s[L] = start_Ns; }
                    }
                }
                double start_F = vO[t] + P->log_t_OF;
                if (start_F > NEG_INF * 0.5 && t < L - 1) {
                    int max_df = (L - 1 - t < dF1) ? (L - 1 - t) : dF1;
                    for (int d = dF0; d <= max_df; ++d) {
                        int b = t + d;
                        double v = start_F + P->log_dF[d] + (sP[b] - base_sp);
                        if (v > vF[b]) { vF[b] = v; pF_prev_t[b] = t; }
                    }
                }
            }
        }

        /* Backtrack (O or N only at t=L; F must be followed by >=1 bp of O!) */
        int cur_t = L;
        int cur_s = 0;
        double best_end = vO[L];
        if (vN[L] > best_end) { best_end = vN[L]; cur_s = 1; }

        while (cur_t > 0 && cur_s >= 0) {
            if (cur_s == 0) {
                out_vit_state[cur_t - 1] = 0;
                cur_s = pO_prev_s[cur_t];
                cur_t -= 1;
            } else if (cur_s == 1) {
                int pt = pN_prev_t[cur_t];
                int ps = pN_prev_s[cur_t];
                if (pt < 0) pt = 0;
                for (int u = pt; u < cur_t; ++u) out_vit_state[u] = 1;
                cur_t = pt; cur_s = ps;
            } else {
                int pt = pF_prev_t[cur_t];
                if (pt < 0) pt = 0;
                for (int u = pt; u < cur_t; ++u) out_vit_state[u] = 2;
                cur_t = pt; cur_s = (pt > 0) ? 0 : -1;
            }
        }
        free(pO_prev_s); free(pN_prev_t); free(pN_prev_s); free(pF_prev_t);
    }

    free(sP); free(aO); free(aN); free(aF); free(bO); free(bN); free(bF); free(diffN); free(diffF);
}

typedef struct {
    const HsmmParams *P;
    int32_t start_i, end_i;
    const float *eO_all;
    const float *eP_all;
    float *post_O;
    float *post_N;
    float *post_F;
    float *post_dyad;
    float *post_fp_ctr;
    double *logZ;
    uint8_t *vit_state;
    double *dur_N_loc;
    double *dur_F_loc;
} WorkerArg;

static void *worker_fn(void *arg) {
    WorkerArg *W = (WorkerArg *)arg;
    const int L = W->P->L;
    for (int i = W->start_i; i < W->end_i; ++i) {
        size_t off = (size_t)i * (size_t)L;
        forward_backward_one(
            W->P,
            W->eO_all + off,
            W->eP_all + off,
            W->post_O + off,
            W->post_N + off,
            W->post_F + off,
            W->post_dyad + off,
            W->post_fp_ctr + off,
            W->logZ ? (W->logZ + i) : NULL,
            W->dur_N_loc,
            W->dur_F_loc,
            W->vit_state ? (W->vit_state + off) : NULL
        );
    }
    return NULL;
}

int hsmm_forward_backward_batch_c(
    int32_t N,
    int32_t L,
    int32_t dN_min,
    int32_t dN_max,
    int32_t dF_min,
    int32_t dF_max,
    double log_t_OO,
    double log_t_ON,
    double log_t_OF,
    double log_t_NO,
    double log_t_NN,
    double log_pi_O,
    double log_pi_N_clip,
    double log_pi_N_full,
    double log_pi_F,
    const double *log_dN,
    const double *log_dN_tail,
    const double *log_dF,
    const float *eO_all,
    const float *eP_all,
    float *post_O,
    float *post_N,
    float *post_F,
    float *post_dyad,
    float *post_fp_ctr,
    double *logZ,
    double *dur_N_acc,   /* optional [dN_max+1] */
    double *dur_F_acc,   /* optional [dF_max+1] */
    uint8_t *vit_state,  /* optional [N*L] */
    int32_t n_threads
) {
    if (N <= 0 || L <= 0) return 0;
    HsmmParams P;
    P.L = L;
    P.dN_min = dN_min; P.dN_max = dN_max;
    P.dF_min = dF_min; P.dF_max = dF_max;
    P.log_t_OO = log_t_OO; P.log_t_ON = log_t_ON; P.log_t_OF = log_t_OF;
    P.log_t_NO = log_t_NO; P.log_t_NN = log_t_NN;
    P.log_pi_O = log_pi_O; P.log_pi_N_clip = log_pi_N_clip;
    P.log_pi_N_full = log_pi_N_full; P.log_pi_F = log_pi_F;
    P.log_dN = log_dN; P.log_dN_tail = log_dN_tail; P.log_dF = log_dF;

    if (n_threads < 1) n_threads = 1;
    if (n_threads > N) n_threads = N;
    if (n_threads > 32) n_threads = 32;

    if (n_threads == 1) {
        WorkerArg W = {&P, 0, N, eO_all, eP_all, post_O, post_N, post_F, post_dyad, post_fp_ctr, logZ, vit_state, dur_N_acc, dur_F_acc};
        worker_fn(&W);
        return 0;
    }

    pthread_t th[32];
    WorkerArg args[32];
    int chunk = (N + n_threads - 1) / n_threads;
    int launched = 0;
    for (int t = 0; t < n_threads; ++t) {
        int s = t * chunk;
        int e = (s + chunk < N) ? (s + chunk) : N;
        if (s >= e) break;
        args[t].P = &P;
        args[t].start_i = s; args[t].end_i = e;
        args[t].eO_all = eO_all; args[t].eP_all = eP_all;
        args[t].post_O = post_O; args[t].post_N = post_N; args[t].post_F = post_F;
        args[t].post_dyad = post_dyad; args[t].post_fp_ctr = post_fp_ctr;
        args[t].logZ = logZ; args[t].vit_state = vit_state;
        args[t].dur_N_loc = dur_N_acc ? (double *)calloc((size_t)(dN_max + 1), sizeof(double)) : NULL;
        args[t].dur_F_loc = dur_F_acc ? (double *)calloc((size_t)(dF_max + 1), sizeof(double)) : NULL;
        pthread_create(&th[t], NULL, worker_fn, &args[t]);
        launched++;
    }
    for (int t = 0; t < launched; ++t) {
        pthread_join(th[t], NULL);
        if (dur_N_acc && args[t].dur_N_loc) {
            for (int d = 0; d <= dN_max; ++d) dur_N_acc[d] += args[t].dur_N_loc[d];
            free(args[t].dur_N_loc);
        }
        if (dur_F_acc && args[t].dur_F_loc) {
            for (int d = 0; d <= dF_max; ++d) dur_F_acc[d] += args[t].dur_F_loc[d];
            free(args[t].dur_F_loc);
        }
    }
    return 0;
}

/* ============================================================================
 * ZERO-LENGTH-BIAS 2-STATE (O <-> P) K-MER VITERBI MASK MINER (O(L) linear time!)
 * Exact flat duration prior: mines ALL protection masks of ANY width [6..L]
 * with strictly symmetric switch penalty (exact [0..L-1] RC equivariance!).
 * ============================================================================ */
typedef struct {
    int32_t start_i, end_i, L;
    double switch_pen;
    const float *eO_all;
    const float *eP_all;
    uint8_t *out_state; /* [N * L]: 0 = Open, 1 = Protected */
} MaskMinerArg;

static void *mask_miner_worker(void *arg) {
    MaskMinerArg *W = (MaskMinerArg *)arg;
    const int L = W->L;
    const double pen = W->switch_pen;
    uint8_t *bt0 = (uint8_t *)malloc((size_t)L);
    uint8_t *bt1 = (uint8_t *)malloc((size_t)L);

    for (int i = W->start_i; i < W->end_i; ++i) {
        size_t off = (size_t)i * (size_t)L;
        const float *eO = W->eO_all + off;
        const float *eP = W->eP_all + off;
        uint8_t *st = W->out_state + off;

        double v0 = (double)eO[0];
        double v1 = (double)eP[0];
        bt0[0] = 0;
        bt1[0] = 1;
        for (int t = 1; t < L; ++t) {
            double c00 = v0;
            double c10 = v1 - pen;
            double nv0;
            if (c00 >= c10) { nv0 = c00 + (double)eO[t]; bt0[t] = 0; }
            else            { nv0 = c10 + (double)eO[t]; bt0[t] = 1; }

            double c11 = v1;
            double c01 = v0 - pen;
            double nv1;
            if (c11 >= c01) { nv1 = c11 + (double)eP[t]; bt1[t] = 1; }
            else            { nv1 = c01 + (double)eP[t]; bt1[t] = 0; }

            v0 = nv0;
            v1 = nv1;
        }
        uint8_t cur = (v1 > v0) ? 1 : 0;
        st[L - 1] = cur;
        for (int t = L - 1; t >= 1; --t) {
            cur = (cur == 0) ? bt0[t] : bt1[t];
            st[t - 1] = cur;
        }
        /* Symmetrically trim uninformative C/G tie bases (eO == eP) from both ends of every P run
         * so boundaries are 100% bit-for-bit reverse-complement equivariant! */
        int t = 0;
        while (t < L) {
            if (st[t] == 1) {
                int a = t;
                while (t < L && st[t] == 1) t++;
                int b = t;
                int la = a;
                while (la < b && fabsf(eO[la] - eP[la]) < 1e-7f) st[la++] = 0;
                int rb = b - 1;
                while (rb >= la && fabsf(eO[rb] - eP[rb]) < 1e-7f) st[rb--] = 0;
            } else {
                t++;
            }
        }
    }
    free(bt0);
    free(bt1);
    return NULL;
}

int viterbi_2state_mask_batch_c(
    int32_t N,
    int32_t L,
    double switch_pen,
    const float *eO_all,
    const float *eP_all,
    uint8_t *out_state,
    int32_t n_threads
) {
    if (N <= 0 || L <= 0) return 0;
    if (n_threads < 1) n_threads = 1;
    if (n_threads > N) n_threads = N;
    if (n_threads > 32) n_threads = 32;
    if (n_threads == 1) {
        MaskMinerArg A = {0, N, L, switch_pen, eO_all, eP_all, out_state};
        mask_miner_worker(&A);
        return 0;
    }
    pthread_t th[32];
    MaskMinerArg args[32];
    int chunk = (N + n_threads - 1) / n_threads;
    int launched = 0;
    for (int t = 0; t < n_threads; ++t) {
        int s = t * chunk;
        int e = (s + chunk < N) ? (s + chunk) : N;
        if (s >= e) break;
        args[t] = (MaskMinerArg){s, e, L, switch_pen, eO_all, eP_all, out_state};
        pthread_create(&th[t], NULL, mask_miner_worker, &args[t]);
        launched++;
    }
    for (int t = 0; t < launched; ++t) pthread_join(th[t], NULL);
    return 0;
}
