//! Athénan-style Minimax Reinforcement Learning (Completed Descent + Tree Learning)
//! for LineTableNet v2, based on Cohen-Solal (2020, arXiv:2008.01188) and
//! Cohen-Solal & Cazenave (AAMAS 2023, arXiv:2012.10700 "Minimax Strikes Back").
//!
//! Architecture:
//! - Lockstep multi-game parallel Completed Descent (G games simultaneously) batching
//!   all pending child evaluations into fat GPU calls (`ltv2_eval_batch`, ~30k evals/s).
//! - Exact EndgameSolver at `empties <= leaf_exact` + global resolved-state cache so exact
//!   disc-difference ground truth propagates upward into midgame nodes.
//! - Persistent game tree `(S, T)` across all moves of each match; harvests only expanded
//!   internal nodes `{(s, v(s)) | s in S}` (Tree Learning, Algorithm 3).
//! - Completed Ordinal Distribution (Algorithm 14, fresh `eps' ~ Uniform(eps_min, 1)`).
//! - Stratified Experience Replay (Algorithm 8, memory `mu` matches, duplication `delta`).
//! - Optional Iter 2 anchor mixing + automatic per-cycle 1-ply evaluation vs Edax L4/L6/L8
//!   and Iter 2 held-out test MAE tracking.

use clap::Parser;
use rand::rngs::StdRng;
use rand::seq::SliceRandom;
use rand::{Rng, SeedableRng};
use std::collections::{HashMap, VecDeque};
use std::ffi::{c_void, CString};
use std::fs::File;
use std::io::{BufRead, BufReader, Read, Seek, SeekFrom, Write};
use std::path::PathBuf;
use std::process::{Child, ChildStdin, ChildStdout, Command, Stdio};
use std::time::Instant;

// ---------------------------------------------------------------------------
// Native HIP LineTableNet v2 / v3 FFI (liblinetable_v2.so + liblinetable_v3.so)
// ---------------------------------------------------------------------------

unsafe extern "C" {
    fn ltv2_create(
        max_b: i32,
        c_emb: i32,
        c: i32,
        n_blocks: i32,
        n_heads: i32,
        use_bf16: i32,
        seed: u64,
    ) -> *mut c_void;
    fn ltv2_destroy(ctx: *mut c_void);
    fn ltv2_load_weights(ctx: *mut c_void, path: *const std::ffi::c_char) -> i32;
    fn ltv2_save_weights(ctx: *mut c_void, path: *const std::ffi::c_char) -> i32;
    fn ltv2_eval_batch(
        ctx: *mut c_void,
        player: *const u64,
        opponent: *const u64,
        sym_ids: *const u8,
        b: i32,
        pred_out: *mut f32,
    );
    fn ltv2_train_step(
        ctx: *mut c_void,
        player: *const u64,
        opponent: *const u64,
        target: *const f32,
        sym_ids: *const u8,
        b: i32,
        lr_emb: f32,
        lr_dense: f32,
        huber_delta: f32,
        out_loss: *mut f32,
        out_mae: *mut f32,
    );

    fn ltv3_create(
        max_b: i32,
        c_emb: i32,
        c: i32,
        n_blocks: i32,
        n_heads: i32,
        use_bf16: i32,
        seed: u64,
    ) -> *mut c_void;
    fn ltv3_destroy(ctx: *mut c_void);
    fn ltv3_load_weights(ctx: *mut c_void, path: *const std::ffi::c_char) -> i32;
    fn ltv3_save_weights(ctx: *mut c_void, path: *const std::ffi::c_char) -> i32;
    fn ltv3_eval_batch(
        ctx: *mut c_void,
        player: *const u64,
        opponent: *const u64,
        sym_ids: *const u8,
        b: i32,
        pred_out: *mut f32,
    );
    fn ltv3_train_step(
        ctx: *mut c_void,
        player: *const u64,
        opponent: *const u64,
        target: *const f32,
        sym_ids: *const u8,
        b: i32,
        lr_emb: f32,
        lr_dense: f32,
        huber_delta: f32,
        out_loss: *mut f32,
        out_mae: *mut f32,
    );

    fn ltv4_create(
        max_b: i32,
        c_emb: i32,
        c: i32,
        n_blocks: i32,
        n_heads: i32,
        use_bf16: i32,
        seed: u64,
    ) -> *mut c_void;
    fn ltv4_destroy(ctx: *mut c_void);
    fn ltv4_load_weights(ctx: *mut c_void, path: *const std::ffi::c_char) -> i32;
    fn ltv4_save_weights(ctx: *mut c_void, path: *const std::ffi::c_char) -> i32;
    fn ltv4_eval_batch(
        ctx: *mut c_void,
        player: *const u64,
        opponent: *const u64,
        sym_ids: *const u8,
        b: i32,
        pred_out: *mut f32,
    );
    fn ltv4_train_step(
        ctx: *mut c_void,
        player: *const u64,
        opponent: *const u64,
        target: *const f32,
        sym_ids: *const u8,
        b: i32,
        lr_emb: f32,
        lr_dense: f32,
        huber_delta: f32,
        out_loss: *mut f32,
        out_mae: *mut f32,
    );
}

// ---------------------------------------------------------------------------
// Othello Bitboard + Exact EndgameSolver (matches ubfm_ai.rs & linetable_v2.hip)
// ---------------------------------------------------------------------------

const PASS_MOVE: u8 = 64;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
struct Board {
    p: u64,
    o: u64,
}

impl Board {
    fn initial() -> Self {
        Self {
            p: 0x0000_0008_1000_0000,
            o: 0x0000_0010_0800_0000,
        }
    }

    #[inline]
    fn empties(self) -> u32 {
        64 - (self.p | self.o).count_ones()
    }

    #[inline]
    fn legal_moves(self) -> u64 {
        legal_moves_bb(self.p, self.o)
    }

    #[inline]
    fn is_terminal(self) -> bool {
        legal_moves_bb(self.p, self.o) == 0 && legal_moves_bb(self.o, self.p) == 0
    }

    #[inline]
    fn terminal_score(self) -> i32 {
        let my = self.p.count_ones() as i32;
        let opp = self.o.count_ones() as i32;
        let emp = 64 - my - opp;
        if my > opp {
            my - opp + emp
        } else if opp > my {
            my - opp - emp
        } else {
            0
        }
    }

    #[inline]
    fn pass(self) -> Self {
        Self { p: self.o, o: self.p }
    }

    #[inline]
    fn play(self, sq: u8) -> Self {
        if sq == PASS_MOVE {
            return self.pass();
        }
        let m = 1u64 << sq;
        let fl = flips_bb(self.p, self.o, m);
        debug_assert!(fl != 0, "illegal move sq={sq}");
        Self {
            p: self.o ^ fl,
            o: self.p | m | fl,
        }
    }

    fn from_xot_seq(seq: &str) -> Result<(Self, bool), String> {
        let mut b = Self::initial();
        let mut black_to_move = true;
        let bytes = seq.trim().as_bytes();
        if bytes.len() % 2 != 0 {
            return Err(format!("odd-length opening: {seq}"));
        }
        for pair in bytes.chunks_exact(2) {
            let s = std::str::from_utf8(pair).map_err(|e| e.to_string())?;
            if s.eq_ignore_ascii_case("pa") {
                if b.legal_moves() != 0 {
                    return Err(format!("illegal pass in {seq}"));
                }
                b = b.pass();
                black_to_move = !black_to_move;
                continue;
            }
            let sq = parse_coord(s).ok_or_else(|| format!("bad coord {s} in {seq}"))?;
            if b.legal_moves() == 0 {
                b = b.pass();
                black_to_move = !black_to_move;
            }
            if (b.legal_moves() & (1u64 << sq)) == 0 {
                return Err(format!("illegal move {s} in {seq}"));
            }
            b = b.play(sq);
            black_to_move = !black_to_move;
        }
        Ok((b, black_to_move))
    }
}

#[inline]
fn legal_moves_bb(p: u64, o: u64) -> u64 {
    let empty = !(p | o);
    let mut moves = 0u64;
    let m = o & 0x7e7e_7e7e_7e7e_7e7e;

    let mut t = m & (p << 1);
    t |= m & (t << 1);
    t |= m & (t << 1);
    t |= m & (t << 1);
    t |= m & (t << 1);
    t |= m & (t << 1);
    moves |= empty & (t << 1) & 0xfefe_fefe_fefe_fefe;

    t = m & (p >> 1);
    t |= m & (t >> 1);
    t |= m & (t >> 1);
    t |= m & (t >> 1);
    t |= m & (t >> 1);
    t |= m & (t >> 1);
    moves |= empty & (t >> 1) & 0x7f7f_7f7f_7f7f_7f7f;

    t = o & (p << 8);
    t |= o & (t << 8);
    t |= o & (t << 8);
    t |= o & (t << 8);
    t |= o & (t << 8);
    t |= o & (t << 8);
    moves |= empty & (t << 8);

    t = o & (p >> 8);
    t |= o & (t >> 8);
    t |= o & (t >> 8);
    t |= o & (t >> 8);
    t |= o & (t >> 8);
    t |= o & (t >> 8);
    moves |= empty & (t >> 8);

    t = m & (p << 9);
    t |= m & (t << 9);
    t |= m & (t << 9);
    t |= m & (t << 9);
    t |= m & (t << 9);
    t |= m & (t << 9);
    moves |= empty & (t << 9) & 0xfefe_fefe_fefe_fefe;

    t = m & (p >> 9);
    t |= m & (t >> 9);
    t |= m & (t >> 9);
    t |= m & (t >> 9);
    t |= m & (t >> 9);
    t |= m & (t >> 9);
    moves |= empty & (t >> 9) & 0x7f7f_7f7f_7f7f_7f7f;

    t = m & (p << 7);
    t |= m & (t << 7);
    t |= m & (t << 7);
    t |= m & (t << 7);
    t |= m & (t << 7);
    t |= m & (t << 7);
    moves |= empty & (t << 7) & 0x7f7f_7f7f_7f7f_7f7f;

    t = m & (p >> 7);
    t |= m & (t >> 7);
    t |= m & (t >> 7);
    t |= m & (t >> 7);
    t |= m & (t >> 7);
    t |= m & (t >> 7);
    moves |= empty & (t >> 7) & 0xfefe_fefe_fefe_fefe;

    moves
}

#[inline]
fn flips_bb(p: u64, o: u64, m: u64) -> u64 {
    let mut fl = 0u64;
    let masked = o & 0x7e7e_7e7e_7e7e_7e7e;

    let mut t = masked & (m << 1);
    t |= masked & (t << 1);
    t |= masked & (t << 1);
    t |= masked & (t << 1);
    t |= masked & (t << 1);
    t |= masked & (t << 1);
    if ((t << 1) & 0xfefe_fefe_fefe_fefe & p) != 0 {
        fl |= t;
    }

    t = masked & (m >> 1);
    t |= masked & (t >> 1);
    t |= masked & (t >> 1);
    t |= masked & (t >> 1);
    t |= masked & (t >> 1);
    t |= masked & (t >> 1);
    if ((t >> 1) & 0x7f7f_7f7f_7f7f_7f7f & p) != 0 {
        fl |= t;
    }

    t = o & (m << 8);
    t |= o & (t << 8);
    t |= o & (t << 8);
    t |= o & (t << 8);
    t |= o & (t << 8);
    t |= o & (t << 8);
    if ((t << 8) & p) != 0 {
        fl |= t;
    }

    t = o & (m >> 8);
    t |= o & (t >> 8);
    t |= o & (t >> 8);
    t |= o & (t >> 8);
    t |= o & (t >> 8);
    t |= o & (t >> 8);
    if ((t >> 8) & p) != 0 {
        fl |= t;
    }

    t = masked & (m << 9);
    t |= masked & (t << 9);
    t |= masked & (t << 9);
    t |= masked & (t << 9);
    t |= masked & (t << 9);
    t |= masked & (t << 9);
    if ((t << 9) & 0xfefe_fefe_fefe_fefe & p) != 0 {
        fl |= t;
    }

    t = masked & (m >> 9);
    t |= masked & (t >> 9);
    t |= masked & (t >> 9);
    t |= masked & (t >> 9);
    t |= masked & (t >> 9);
    t |= masked & (t >> 9);
    if ((t >> 9) & 0x7f7f_7f7f_7f7f_7f7f & p) != 0 {
        fl |= t;
    }

    t = masked & (m << 7);
    t |= masked & (t << 7);
    t |= masked & (t << 7);
    t |= masked & (t << 7);
    t |= masked & (t << 7);
    t |= masked & (t << 7);
    if ((t << 7) & 0x7f7f_7f7f_7f7f_7f7f & p) != 0 {
        fl |= t;
    }

    t = masked & (m >> 7);
    t |= masked & (t >> 7);
    t |= masked & (t >> 7);
    t |= masked & (t >> 7);
    t |= masked & (t >> 7);
    t |= masked & (t >> 7);
    if ((t >> 7) & 0xfefe_fefe_fefe_fefe & p) != 0 {
        fl |= t;
    }

    fl
}

fn parse_coord(s: &str) -> Option<u8> {
    let b = s.trim().as_bytes();
    if b.len() != 2 {
        return None;
    }
    let c = b[0].to_ascii_lowercase().checked_sub(b'a')?;
    let r = b[1].checked_sub(b'1')?;
    if c < 8 && r < 8 {
        Some(r * 8 + c)
    } else {
        None
    }
}

fn format_coord(sq: u8) -> String {
    if sq == PASS_MOVE {
        return "pass".to_string();
    }
    let r = sq / 8;
    let c = sq % 8;
    format!("{}{}", (b'a' + c) as char, (b'1' + r) as char)
}

#[derive(Clone, Copy)]
struct ExactTtEntry {
    p: u64,
    o: u64,
    lower: i8,
    upper: i8,
    best_move: u8,
}

impl Default for ExactTtEntry {
    fn default() -> Self {
        Self {
            p: 0,
            o: 0,
            lower: -64,
            upper: 64,
            best_move: 64,
        }
    }
}

struct EndgameSolver {
    tt: Vec<ExactTtEntry>,
    mask: usize,
    nodes: usize,
}

impl EndgameSolver {
    fn new(tt_bits: u32) -> Self {
        let size = 1usize << tt_bits;
        Self {
            tt: vec![ExactTtEntry::default(); size],
            mask: size - 1,
            nodes: 0,
        }
    }

    #[inline]
    fn hash(p: u64, o: u64) -> usize {
        let mut x = p.wrapping_mul(0x9e37_79b9_7f4a_7c15) ^ o.wrapping_mul(0xbf58_476d_1ce4_e5b9);
        x ^= x >> 30;
        x = x.wrapping_mul(0x94d0_49bb_1331_11eb);
        (x ^ (x >> 31)) as usize
    }

    #[inline]
    fn terminal_i32(p: u64, o: u64) -> i32 {
        let pc = p.count_ones() as i32;
        let oc = o.count_ones() as i32;
        let diff = pc - oc;
        let emp = 64 - pc - oc;
        if diff > 0 {
            diff + emp
        } else if diff < 0 {
            diff - emp
        } else {
            0
        }
    }

    fn solve_score(&mut self, board: Board) -> i32 {
        let emp = board.empties();
        self.ab(board.p, board.o, emp, -64, 64, false)
    }

    #[inline]
    fn quadrant_parity_mask(empty: u64) -> u64 {
        const Q0: u64 = 0x0000_0000_0f0f_0f0f;
        const Q1: u64 = 0x0000_0000_f0f0_f0f0;
        const Q2: u64 = 0x0f0f_0f0f_0000_0000;
        const Q3: u64 = 0xf0f0_f0f0_0000_0000;
        let mut mask = 0u64;
        if ((empty & Q0).count_ones() & 1) != 0 {
            mask |= Q0;
        }
        if ((empty & Q1).count_ones() & 1) != 0 {
            mask |= Q1;
        }
        if ((empty & Q2).count_ones() & 1) != 0 {
            mask |= Q2;
        }
        if ((empty & Q3).count_ones() & 1) != 0 {
            mask |= Q3;
        }
        mask
    }

    fn ab(&mut self, p: u64, o: u64, empties: u32, mut alpha: i32, mut beta: i32, passed: bool) -> i32 {
        self.nodes += 1;
        if empties == 0 {
            return (p.count_ones() as i32) - (o.count_ones() as i32);
        }
        if empties == 1 {
            let m = !(p | o);
            let fl = flips_bb(p, o, m);
            if fl != 0 {
                let pc = (p | fl | m).count_ones() as i32;
                return pc * 2 - 64;
            }
            let fl_o = flips_bb(o, p, m);
            if fl_o != 0 {
                let oc = (o | fl_o | m).count_ones() as i32;
                return 64 - oc * 2;
            }
            return Self::terminal_i32(p, o);
        }

        let orig_alpha = alpha;
        let orig_beta = beta;
        let use_tt = empties >= 5;
        let mut tt_mv = 64u8;
        let idx = if use_tt { Self::hash(p, o) & self.mask } else { 0 };
        if use_tt {
            let e = self.tt[idx];
            if e.p == p && e.o == o {
                if (e.lower as i32) >= beta {
                    return e.lower as i32;
                }
                if (e.upper as i32) <= alpha {
                    return e.upper as i32;
                }
                if (e.lower as i32) > alpha {
                    alpha = e.lower as i32;
                }
                if (e.upper as i32) < beta {
                    beta = e.upper as i32;
                }
                if alpha >= beta {
                    return alpha;
                }
                tt_mv = e.best_move;
            }
        }

        let mut moves = legal_moves_bb(p, o);
        if moves == 0 {
            if passed {
                return Self::terminal_i32(p, o);
            }
            return -self.ab(o, p, empties, -beta, -alpha, true);
        }

        if empties <= 4 {
            let mut best = -65i32;
            while moves != 0 {
                let sq = moves.trailing_zeros() as u8;
                moves &= moves - 1;
                let m = 1u64 << sq;
                let fl = flips_bb(p, o, m);
                let sc = -self.ab(o ^ fl, p | fl | m, empties - 1, -beta, -alpha, false);
                if sc > best {
                    best = sc;
                    if sc > alpha {
                        alpha = sc;
                        if alpha >= beta {
                            return best;
                        }
                    }
                }
            }
            return best;
        }

        let mut best = -65i32;
        let mut best_mv = 64u8;

        if tt_mv < 64 && (moves & (1u64 << tt_mv)) != 0 {
            moves &= !(1u64 << tt_mv);
            let m = 1u64 << tt_mv;
            let fl = flips_bb(p, o, m);
            let sc = -self.ab(o ^ fl, p | fl | m, empties - 1, -beta, -alpha, false);
            best = sc;
            best_mv = tt_mv;
            if sc > alpha {
                alpha = sc;
                if alpha >= beta {
                    let e = &mut self.tt[idx];
                    if e.p != p || e.o != o {
                        *e = ExactTtEntry { p, o, lower: sc as i8, upper: 64, best_move: tt_mv };
                    } else {
                        if (sc as i8) > e.lower {
                            e.lower = sc as i8;
                        }
                        e.best_move = tt_mv;
                    }
                    return sc;
                }
            }
        }

        let parity_mask = Self::quadrant_parity_mask(!(p | o));
        let mut mv_list = [(0u8, 0i32); 36];
        let mut n = 0usize;
        if empties >= 7 {
            while moves != 0 {
                let sq = moves.trailing_zeros() as u8;
                moves &= moves - 1;
                let m = 1u64 << sq;
                let fl = flips_bb(p, o, m);
                let opp_mob = legal_moves_bb(o ^ fl, p | fl | m).count_ones() as i32;
                let mut key = -opp_mob * 8;
                if (m & parity_mask) != 0 {
                    key += 12;
                }
                if (m & 0x8100_0000_0000_0081) != 0 {
                    key += 32;
                }
                mv_list[n] = (sq, key);
                n += 1;
            }
            mv_list[..n].sort_unstable_by(|a, b| b.1.cmp(&a.1));
        } else {
            let mut m_odd = moves & parity_mask;
            let mut m_even = moves & !parity_mask;
            while m_odd != 0 {
                let sq = m_odd.trailing_zeros() as u8;
                m_odd &= m_odd - 1;
                mv_list[n] = (sq, 0);
                n += 1;
            }
            while m_even != 0 {
                let sq = m_even.trailing_zeros() as u8;
                m_even &= m_even - 1;
                mv_list[n] = (sq, 0);
                n += 1;
            }
        }

        for i in 0..n {
            let sq = mv_list[i].0;
            let m = 1u64 << sq;
            let fl = flips_bb(p, o, m);
            let sc = if best > -65 && empties >= 8 {
                let mut s = -self.ab(o ^ fl, p | fl | m, empties - 1, -alpha - 1, -alpha, false);
                if s > alpha && s < beta {
                    s = -self.ab(o ^ fl, p | fl | m, empties - 1, -beta, -alpha, false);
                }
                s
            } else {
                -self.ab(o ^ fl, p | fl | m, empties - 1, -beta, -alpha, false)
            };
            if sc > best {
                best = sc;
                best_mv = sq;
                if sc > alpha {
                    alpha = sc;
                    if alpha >= beta {
                        break;
                    }
                }
            }
        }

        if use_tt {
            let e = &mut self.tt[idx];
            if e.p != p || e.o != o {
                *e = ExactTtEntry { p, o, lower: -64, upper: 64, best_move: best_mv };
            } else if best_mv < 64 {
                e.best_move = best_mv;
            }
            if best <= orig_alpha {
                if (best as i8) < e.upper {
                    e.upper = best as i8;
                }
            } else if best >= orig_beta {
                if (best as i8) > e.lower {
                    e.lower = best as i8;
                }
            } else {
                e.lower = best as i8;
                e.upper = best as i8;
            }
        }
        best
    }
}

// ---------------------------------------------------------------------------
// Evaluator Trait (GPU LineTableNet v2 + CPU MockEval for unit tests)
// ---------------------------------------------------------------------------

trait BatchEval {
    fn eval_batch(&mut self, boards: &[Board]) -> Vec<f32>;
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ModelVersion {
    V2,
    V3,
    V4,
}

impl ModelVersion {
    fn label(self) -> &'static str {
        match self {
            ModelVersion::V2 => "v2",
            ModelVersion::V3 => "v3",
            ModelVersion::V4 => "v4",
        }
    }
}

struct ModelHeader {
    version: ModelVersion,
    c_emb: i32,
    c: i32,
    n_blocks: i32,
    n_heads: i32,
    step: u64,
}

fn read_model_header(path: &PathBuf) -> ModelHeader {
    let mut f = File::open(path).unwrap_or_else(|e| panic!("failed to open {}: {e}", path.display()));
    let mut buf = [0u8; 40];
    f.read_exact(&mut buf).expect("failed to read .ltv2/.ltv3 header");
    let version = if &buf[0..8] == b"LTV20001" {
        ModelVersion::V2
    } else if &buf[0..8] == b"LTV30001" {
        ModelVersion::V3
    } else if &buf[0..8] == b"LTV40001" {
        ModelVersion::V4
    } else {
        panic!(
            "expected LTV20001/LTV30001/LTV40001 magic in {}, got {:?}",
            path.display(),
            &buf[0..8]
        );
    };
    let rd_i32 = |o: usize| i32::from_le_bytes(buf[o..o + 4].try_into().unwrap());
    let step = u64::from_le_bytes(buf[32..40].try_into().unwrap());
    ModelHeader {
        version,
        c_emb: rd_i32(8),
        c: rd_i32(12),
        n_blocks: rd_i32(16),
        n_heads: rd_i32(20),
        step,
    }
}

struct GpuTrainer {
    version: ModelVersion,
    ctx: *mut c_void,
    max_b: usize,
    pl_buf: Vec<u64>,
    op_buf: Vec<u64>,
    out_buf: Vec<f32>,
}

impl GpuTrainer {
    fn new(weights_path: &PathBuf, max_b: usize, use_bf16: bool, seed: u64) -> (Self, ModelHeader) {
        let hdr = read_model_header(weights_path);
        let ctx = unsafe {
            match hdr.version {
                ModelVersion::V2 => ltv2_create(
                    max_b as i32,
                    hdr.c_emb,
                    hdr.c,
                    hdr.n_blocks,
                    hdr.n_heads,
                    i32::from(use_bf16),
                    seed,
                ),
                ModelVersion::V3 => ltv3_create(
                    max_b as i32,
                    hdr.c_emb,
                    hdr.c,
                    hdr.n_blocks,
                    hdr.n_heads,
                    i32::from(use_bf16),
                    seed,
                ),
                ModelVersion::V4 => ltv4_create(
                    max_b as i32,
                    hdr.c_emb,
                    hdr.c,
                    hdr.n_blocks,
                    hdr.n_heads,
                    i32::from(use_bf16),
                    seed,
                ),
            }
        };
        assert!(!ctx.is_null(), "lt{}_create failed", hdr.version.label());
        let cstr = CString::new(weights_path.to_str().expect("utf8 path")).unwrap();
        let rc = unsafe {
            match hdr.version {
                ModelVersion::V2 => ltv2_load_weights(ctx, cstr.as_ptr()),
                ModelVersion::V3 => ltv3_load_weights(ctx, cstr.as_ptr()),
                ModelVersion::V4 => ltv4_load_weights(ctx, cstr.as_ptr()),
            }
        };
        assert_eq!(rc, 0, "lt{}_load_weights failed on {}", hdr.version.label(), weights_path.display());
        (
            Self {
                version: hdr.version,
                ctx,
                max_b,
                pl_buf: Vec::with_capacity(max_b),
                op_buf: Vec::with_capacity(max_b),
                out_buf: vec![0.0f32; max_b],
            },
            hdr,
        )
    }

    fn save(&self, path: &PathBuf) {
        let cstr = CString::new(path.to_str().expect("utf8 path")).unwrap();
        let rc = unsafe {
            match self.version {
                ModelVersion::V2 => ltv2_save_weights(self.ctx, cstr.as_ptr()),
                ModelVersion::V3 => ltv3_save_weights(self.ctx, cstr.as_ptr()),
                ModelVersion::V4 => ltv4_save_weights(self.ctx, cstr.as_ptr()),
            }
        };
        assert_eq!(rc, 0, "lt{}_save_weights failed to {}", self.version.label(), path.display());
    }

    fn train_step(
        &mut self,
        pl: &[u64],
        op: &[u64],
        tgt: &[f32],
        lr_emb: f32,
        lr_dense: f32,
        huber_delta: f32,
    ) -> (f32, f32) {
        let b = pl.len();
        assert!(b > 0 && b <= self.max_b);
        let mut loss = 0.0f32;
        let mut mae = 0.0f32;
        unsafe {
            match self.version {
                ModelVersion::V2 => ltv2_train_step(
                    self.ctx,
                    pl.as_ptr(),
                    op.as_ptr(),
                    tgt.as_ptr(),
                    std::ptr::null(),
                    b as i32,
                    lr_emb,
                    lr_dense,
                    huber_delta,
                    &mut loss,
                    &mut mae,
                ),
                ModelVersion::V3 => ltv3_train_step(
                    self.ctx,
                    pl.as_ptr(),
                    op.as_ptr(),
                    tgt.as_ptr(),
                    std::ptr::null(),
                    b as i32,
                    lr_emb,
                    lr_dense,
                    huber_delta,
                    &mut loss,
                    &mut mae,
                ),
                ModelVersion::V4 => ltv4_train_step(
                    self.ctx,
                    pl.as_ptr(),
                    op.as_ptr(),
                    tgt.as_ptr(),
                    std::ptr::null(),
                    b as i32,
                    lr_emb,
                    lr_dense,
                    huber_delta,
                    &mut loss,
                    &mut mae,
                ),
            }
        }
        (loss, mae)
    }
}

impl Drop for GpuTrainer {
    fn drop(&mut self) {
        unsafe {
            match self.version {
                ModelVersion::V2 => ltv2_destroy(self.ctx),
                ModelVersion::V3 => ltv3_destroy(self.ctx),
                ModelVersion::V4 => ltv4_destroy(self.ctx),
            }
        }
    }
}

impl BatchEval for GpuTrainer {
    fn eval_batch(&mut self, boards: &[Board]) -> Vec<f32> {
        let n = boards.len();
        if n == 0 {
            return Vec::new();
        }
        let mut res = vec![0.0f32; n];
        let mut start = 0;
        while start < n {
            let b = (n - start).min(self.max_b);
            self.pl_buf.clear();
            self.op_buf.clear();
            for bd in &boards[start..start + b] {
                self.pl_buf.push(bd.p);
                self.op_buf.push(bd.o);
            }
            unsafe {
                match self.version {
                    ModelVersion::V2 => ltv2_eval_batch(
                        self.ctx,
                        self.pl_buf.as_ptr(),
                        self.op_buf.as_ptr(),
                        std::ptr::null(),
                        b as i32,
                        self.out_buf.as_mut_ptr(),
                    ),
                    ModelVersion::V3 => ltv3_eval_batch(
                        self.ctx,
                        self.pl_buf.as_ptr(),
                        self.op_buf.as_ptr(),
                        std::ptr::null(),
                        b as i32,
                        self.out_buf.as_mut_ptr(),
                    ),
                    ModelVersion::V4 => ltv4_eval_batch(
                        self.ctx,
                        self.pl_buf.as_ptr(),
                        self.op_buf.as_ptr(),
                        std::ptr::null(),
                        b as i32,
                        self.out_buf.as_mut_ptr(),
                    ),
                }
            }
            for i in 0..b {
                res[start + i] = self.out_buf[i].clamp(-64.0, 64.0);
            }
            start += b;
        }
        res
    }
}

// ---------------------------------------------------------------------------
// Completed Descent (Algorithms 10, 11, 14) with Multi-Game Lockstep Batching
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum CompletionMode {
    /// Score-exact resolution: `resolved` only when all children resolved (or +64 max score).
    /// Keeps disc-difference training targets unbiased for warm-started [-64, +64] nets.
    Score,
    /// Paper WDL completion (Algorithm 11): `resolved = (|comp| == 1) || all children resolved`.
    Wdl,
}

#[inline]
fn score_sign(v: f32) -> i8 {
    if v > 0.0 {
        1
    } else if v < 0.0 {
        -1
    } else {
        0
    }
}

#[derive(Clone)]
struct ChildEdge {
    mv: u8,
    child: Board,
    val: f32,       // from parent's perspective (= -child.val)
    comp: i8,       // from parent's perspective (= -child.comp)
    resolved: bool, // child resolved
    visits: u32,
}

#[derive(Clone)]
struct TreeNode {
    val: f32,       // backed-up minimax score from this node's perspective
    comp: i8,       // +1 win, 0 draw/unresolved, -1 loss
    resolved: bool,
    total_visits: u32, // how many full Descent backups have updated this node
    children: Vec<ChildEdge>,
}

impl TreeNode {
    fn new_terminal(score: i32) -> Self {
        let v = score as f32;
        Self {
            val: v,
            comp: score_sign(v),
            resolved: true,
            total_visits: 1,
            children: Vec::new(),
        }
    }

    fn recompute(&mut self, mode: CompletionMode) {
        if self.children.is_empty() {
            return;
        }
        let mut all_res = true;
        for e in &self.children {
            if !e.resolved {
                all_res = false;
                break;
            }
        }
        match mode {
            CompletionMode::Score => {
                // Maximize (val, visits)
                let mut best = &self.children[0];
                for e in &self.children[1..] {
                    if e.val > best.val || (e.val == best.val && e.visits > best.visits) {
                        best = e;
                    }
                }
                self.val = best.val;
                self.resolved = all_res || (best.resolved && best.val >= 64.0);
                self.comp = if self.resolved {
                    score_sign(self.val)
                } else if best.resolved && best.val > 0.0 {
                    1
                } else {
                    0
                };
            }
            CompletionMode::Wdl => {
                // Algorithm 11: completed_best_action maximizes (comp, val, visits)
                let mut best = &self.children[0];
                for e in &self.children[1..] {
                    let better = (e.comp, e.val, e.visits) > (best.comp, best.val, best.visits);
                    if better {
                        best = e;
                    }
                }
                self.comp = best.comp;
                self.val = best.val;
                self.resolved = (self.comp != 0) || all_res;
            }
        }
    }

    /// Pick best unresolved child for Descent (Algorithm 11 `completed_best_action_dual`:
    /// breaks ties in favor of FEWEST visits).
    fn pick_descent_child(&mut self, mode: CompletionMode) -> Option<usize> {
        let mut best_idx: Option<usize> = None;
        for (i, e) in self.children.iter().enumerate() {
            if e.resolved {
                continue;
            }
            best_idx = match best_idx {
                None => Some(i),
                Some(bi) => {
                    let b = &self.children[bi];
                    let better = match mode {
                        CompletionMode::Score => {
                            e.val > b.val || (e.val == b.val && e.visits < b.visits)
                        }
                        CompletionMode::Wdl => {
                            e.comp > b.comp
                                || (e.comp == b.comp
                                    && (e.val > b.val || (e.val == b.val && e.visits < b.visits)))
                        }
                    };
                    if better { Some(i) } else { Some(bi) }
                }
            };
        }
        if let Some(i) = best_idx {
            self.children[i].visits = self.children[i].visits.saturating_add(1);
        }
        best_idx
    }
}

/// Algorithm 14 + Section 5 Completed Ordinal Distribution:
/// - If any move is proved winning (`comp == +1` & `resolved`), play the best winning move.
/// - Otherwise restrict to non-proved-losing moves (if any exist).
/// - Sort remaining moves descending by `(comp, val)`, draw `eps_prime ~ Uniform(eps_min, 1.0)`,
///   and pick rank `i` with conditional probability `(eps_prime * (n - i - 1) + 1) / (n - i)`.
fn select_ordinal_move(
    node: &TreeNode,
    mode: CompletionMode,
    eps_min: f64,
    rng: &mut StdRng,
) -> u8 {
    debug_assert!(!node.children.is_empty());
    if node.children.len() == 1 {
        return node.children[0].mv;
    }

    // Completed action selection (Section 5, p. 32):
    // 1. If a proved winning move exists (exact win > 0), play the highest-scoring proved win.
    let mut best_win: Option<&ChildEdge> = None;
    for e in &node.children {
        if e.resolved && e.val > 0.0 {
            best_win = match best_win {
                None => Some(e),
                Some(bw) => if e.val > bw.val { Some(e) } else { Some(bw) },
            };
        }
    }
    if let Some(w) = best_win {
        // In Wdl mode, immediately play proved win; in Score mode, play it if no unresolved move
        // has a strictly higher value estimate (avoids locking into +2 when +16 is unexplored).
        if mode == CompletionMode::Wdl
            || node.children.iter().all(|e| e.resolved || e.val <= w.val)
        {
            return w.mv;
        }
    }

    // 2. Filter out proved losses if at least one non-losing move exists.
    let mut cand: Vec<&ChildEdge> = node
        .children
        .iter()
        .filter(|e| !(e.resolved && e.val < 0.0))
        .collect();
    if cand.is_empty() {
        cand = node.children.iter().collect();
    }

    cand.sort_by(|a, b| {
        b.comp
            .cmp(&a.comp)
            .then_with(|| b.val.total_cmp(&a.val))
            .then_with(|| b.visits.cmp(&a.visits))
    });

    let n = cand.len();
    let eps_prime: f64 = if eps_min >= 1.0 {
        1.0
    } else {
        rng.gen_range(eps_min.clamp(0.0, 1.0)..=1.0)
    };
    for (i, e) in cand.iter().enumerate() {
        let rem = (n - i) as f64;
        let p = (eps_prime * (rem - 1.0) + 1.0) / rem;
        if rng.gen_range(0.0..1.0) <= p {
            return e.mv;
        }
    }
    cand[n - 1].mv
}

struct PendingExpansion {
    board: Board,
    edges: Vec<ChildEdge>,
    /// Indices into `edges` that need GPU evaluation, and their slot in the shared GPU batch.
    gpu_slots: Vec<(usize, usize)>,
}

struct GameSlot {
    root: Board,
    cur: Board,
    path: Vec<(Board, usize)>,
    tree: HashMap<Board, TreeNode>,
    iters_done: usize,
    moves_played: usize,
    pending: Option<PendingExpansion>,
}

impl GameSlot {
    fn new(opening: Board) -> Self {
        Self {
            root: opening,
            cur: opening,
            path: Vec::with_capacity(64),
            tree: HashMap::with_capacity(4096),
            iters_done: 0,
            moves_played: 0,
            pending: None,
        }
    }

    fn reset(&mut self, opening: Board) {
        self.root = opening;
        self.cur = opening;
        self.path.clear();
        self.tree.clear();
        self.iters_done = 0;
        self.moves_played = 0;
        self.pending = None;
    }

    /// Harvest expanded internal non-terminal states from `S` (Tree Learning, Algorithm 3).
    /// Keeps exact-resolved nodes unconditionally, and unresolved nodes only if `total_visits >= min_visits`.
    fn harvest_tree_samples(
        &self,
        min_empties: u32,
        max_empties: u32,
        min_visits: u32,
    ) -> (Vec<(u64, u64, f32)>, usize) {
        let mut out = Vec::with_capacity(self.tree.len());
        let mut exact_cnt = 0usize;
        for (&b, node) in &self.tree {
            let emp = b.empties();
            if emp >= min_empties
                && emp <= max_empties
                && !b.is_terminal()
                && (node.resolved || node.total_visits >= min_visits)
            {
                if node.resolved {
                    exact_cnt += 1;
                }
                out.push((b.p, b.o, node.val.clamp(-64.0, 64.0)));
            }
        }
        (out, exact_cnt)
    }
}

struct SelfPlayStats {
    games_done: usize,
    harvested_nodes: usize,
    harvested_exact: usize,
    gpu_evals: usize,
    gpu_batches: usize,
    exact_solves: usize,
    cache_hits: usize,
}

struct DescentRunner {
    slots: Vec<GameSlot>,
    openings: Vec<Board>,
    opening_cursor: usize,
    random_starts: Vec<Board>,
    random_start_prob: f64,
    solver: EndgameSolver,
    global_resolved: HashMap<Board, i8>,
    max_global_resolved: usize,
    mode: CompletionMode,
    iters_per_move: usize,
    leaf_exact: u32,
    min_visits: u32,
    ord_eps_min: f64,
    max_gpu_batch: usize,
    rng: StdRng,
}

impl DescentRunner {
    #[allow(clippy::too_many_arguments)]
    fn new(
        num_games: usize,
        openings: Vec<Board>,
        random_starts: Vec<Board>,
        random_start_prob: f64,
        mode: CompletionMode,
        iters_per_move: usize,
        leaf_exact: u32,
        min_visits: u32,
        ord_eps_min: f64,
        max_gpu_batch: usize,
        seed: u64,
    ) -> Self {
        let mut rng = StdRng::seed_from_u64(seed);
        let mut ops = openings;
        if ops.is_empty() {
            ops.push(Board::initial());
        } else {
            ops.shuffle(&mut rng);
        }
        let mut runner = Self {
            slots: Vec::with_capacity(num_games),
            openings: ops,
            opening_cursor: 0,
            random_starts,
            random_start_prob: random_start_prob.clamp(0.0, 1.0),
            solver: EndgameSolver::new(20),
            global_resolved: HashMap::with_capacity(262_144),
            max_global_resolved: 2_000_000,
            mode,
            iters_per_move,
            leaf_exact,
            min_visits: min_visits.max(1),
            ord_eps_min,
            max_gpu_batch,
            rng,
        };
        for _ in 0..num_games {
            let ob = runner.next_opening();
            runner.slots.push(GameSlot::new(ob));
        }
        runner
    }

    fn set_random_starts(&mut self, mut starts: Vec<Board>) {
        starts.shuffle(&mut self.rng);
        self.random_starts = starts;
    }

    fn next_opening(&mut self) -> Board {
        if !self.random_starts.is_empty() && self.rng.gen_range(0.0..1.0) < self.random_start_prob {
            if let Some(b) = self.random_starts.pop() {
                return b;
            }
        }
        if self.opening_cursor >= self.openings.len() {
            self.openings.shuffle(&mut self.rng);
            self.opening_cursor = 0;
        }
        let b = self.openings[self.opening_cursor];
        self.opening_cursor += 1;
        b
    }

    #[inline]
    fn resolve_if_exact(&mut self, b: Board, stats: &mut SelfPlayStats) -> Option<i32> {
        if b.is_terminal() {
            return Some(b.terminal_score());
        }
        if let Some(&sc) = self.global_resolved.get(&b) {
            stats.cache_hits += 1;
            return Some(sc as i32);
        }
        if self.leaf_exact > 0 && b.empties() <= self.leaf_exact {
            let sc = self.solver.solve_score(b);
            stats.exact_solves += 1;
            self.cache_exact(b, sc);
            return Some(sc);
        }
        None
    }

    #[inline]
    fn cache_exact(&mut self, b: Board, sc: i32) {
        if self.global_resolved.len() >= self.max_global_resolved {
            self.global_resolved.clear();
        }
        self.global_resolved.insert(b, sc.clamp(-64, 64) as i8);
    }

    /// Unwind a game's descent stack from `leaf_val/comp/resolved` back to root,
    /// updating every ancestor in `slot.tree`, then start next iteration or play move.
    #[allow(clippy::too_many_arguments)]
    fn unwind_and_advance(
        slot: &mut GameSlot,
        mut child_val: f32,
        mut child_comp: i8,
        mut child_res: bool,
        mode: CompletionMode,
        iters_per_move: usize,
        min_visits: u32,
        ord_eps_min: f64,
        global_resolved: &mut HashMap<Board, i8>,
        max_global_resolved: usize,
        rng: &mut StdRng,
    ) -> Option<(Vec<(u64, u64, f32)>, usize)> {
        while let Some((parent_b, edge_idx)) = slot.path.pop() {
            let node = slot.tree.get_mut(&parent_b).expect("parent must exist in S");
            node.total_visits = node.total_visits.saturating_add(1);
            let e = &mut node.children[edge_idx];
            e.val = -child_val;
            e.comp = -child_comp;
            e.resolved = child_res;
            node.recompute(mode);
            child_val = node.val;
            child_comp = node.comp;
            child_res = node.resolved;
            if child_res && mode == CompletionMode::Score {
                if global_resolved.len() >= max_global_resolved {
                    global_resolved.clear();
                }
                global_resolved.insert(parent_b, child_val.round().clamp(-64.0, 64.0) as i8);
            }
        }

        // Completed 1 full Descent iteration back to `slot.root`
        slot.iters_done += 1;
        slot.cur = slot.root;

        let root_resolved = slot
            .tree
            .get(&slot.root)
            .map(|n| n.resolved)
            .unwrap_or(false);

        if slot.iters_done >= iters_per_move || root_resolved {
            // Advance root move via Completed Ordinal Distribution (and loop through forced passes)
            let mv = {
                let rnode = slot.tree.get(&slot.root).expect("root expanded");
                select_ordinal_move(rnode, mode, ord_eps_min, rng)
            };
            slot.root = slot.root.play(mv);
            slot.moves_played += 1;
            // Auto-advance forced single passes or check terminal
            while !slot.root.is_terminal() && slot.root.legal_moves() == 0 {
                slot.root = slot.root.pass();
            }
            slot.cur = slot.root;
            slot.iters_done = 0;

            if slot.root.is_terminal() {
                return Some(slot.harvest_tree_samples(1, 59, min_visits));
            }
        }
        None
    }

    /// Run lockstep batched Descent until `target_games` full games complete.
    fn generate_games<E: BatchEval>(
        &mut self,
        eval: &mut E,
        target_games: usize,
    ) -> (Vec<Vec<(u64, u64, f32)>>, SelfPlayStats) {
        let mut completed: Vec<Vec<(u64, u64, f32)>> = Vec::with_capacity(target_games);
        let mut stats = SelfPlayStats {
            games_done: 0,
            harvested_nodes: 0,
            harvested_exact: 0,
            gpu_evals: 0,
            gpu_batches: 0,
            exact_solves: 0,
            cache_hits: 0,
        };
        let mut gpu_boards: Vec<Board> = Vec::with_capacity(self.max_gpu_batch + 32);

        while completed.len() < target_games {
            gpu_boards.clear();

            // 1. Advance every game slot on CPU until it needs a GPU batch (or hits batch cap).
            for gi in 0..self.slots.len() {
                if completed.len() >= target_games {
                    break;
                }
                if self.slots[gi].pending.is_some() {
                    continue;
                }
                // Step game `gi` downward until it pauses for GPU eval or completes target_games.
                loop {
                    if completed.len() >= target_games {
                        break;
                    }
                    let cur = self.slots[gi].cur;

                    // Case A: Already in S (expanded internal node in this match's DAG)
                    if let Some((is_res, val, comp)) = self.slots[gi]
                        .tree
                        .get(&cur)
                        .map(|n| (n.resolved, n.val, n.comp))
                    {
                        if is_res {
                            let done = Self::unwind_and_advance(
                                &mut self.slots[gi],
                                val,
                                comp,
                                true,
                                self.mode,
                                self.iters_per_move,
                                self.min_visits,
                                self.ord_eps_min,
                                &mut self.global_resolved,
                                self.max_global_resolved,
                                &mut self.rng,
                            );
                            if let Some((samples, ex_cnt)) = done {
                                stats.games_done += 1;
                                stats.harvested_nodes += samples.len();
                                stats.harvested_exact += ex_cnt;
                                completed.push(samples);
                                let ob = self.next_opening();
                                self.slots[gi].reset(ob);
                            }
                            continue;
                        }
                        // Pick best unresolved child (Algorithm 11 dual) & descend
                        let chosen = self.slots[gi]
                            .tree
                            .get_mut(&cur)
                            .unwrap()
                            .pick_descent_child(self.mode);
                        if let Some(edge_idx) = chosen {
                            let next_b = self.slots[gi].tree[&cur].children[edge_idx].child;
                            // Sync edge from DAG if child already resolved via another transposition
                            if let Some(cn) = self.slots[gi].tree.get(&next_b) {
                                if cn.resolved {
                                    let (cv, cc) = (cn.val, cn.comp);
                                    self.slots[gi].path.push((cur, edge_idx));
                                    let done = Self::unwind_and_advance(
                                        &mut self.slots[gi],
                                        cv,
                                        cc,
                                        true,
                                        self.mode,
                                        self.iters_per_move,
                                        self.min_visits,
                                        self.ord_eps_min,
                                        &mut self.global_resolved,
                                        self.max_global_resolved,
                                        &mut self.rng,
                                    );
                                    if let Some((samples, ex_cnt)) = done {
                                        stats.games_done += 1;
                                        stats.harvested_nodes += samples.len();
                                        stats.harvested_exact += ex_cnt;
                                        completed.push(samples);
                                        let ob = self.next_opening();
                                        self.slots[gi].reset(ob);
                                    }
                                    continue;
                                }
                            }
                            self.slots[gi].path.push((cur, edge_idx));
                            self.slots[gi].cur = next_b;
                            continue;
                        } else {
                            // All children resolved -> recompute & unwind
                            let (nv, nc, nr) = {
                                let node = self.slots[gi].tree.get_mut(&cur).unwrap();
                                node.recompute(self.mode);
                                (node.val, node.comp, node.resolved)
                            };
                            let done = Self::unwind_and_advance(
                                &mut self.slots[gi],
                                nv,
                                nc,
                                nr,
                                self.mode,
                                self.iters_per_move,
                                self.min_visits,
                                self.ord_eps_min,
                                &mut self.global_resolved,
                                self.max_global_resolved,
                                &mut self.rng,
                            );
                            if let Some((samples, ex_cnt)) = done {
                                stats.games_done += 1;
                                stats.harvested_nodes += samples.len();
                                stats.harvested_exact += ex_cnt;
                                completed.push(samples);
                                let ob = self.next_opening();
                                self.slots[gi].reset(ob);
                            }
                            continue;
                        }
                    }

                    // Case B: `cur` is NOT in S yet — check exact/terminal/cache first!
                    if let Some(exact_sc) = self.resolve_if_exact(cur, &mut stats) {
                        let node = TreeNode::new_terminal(exact_sc);
                        let (nv, nc) = (node.val, node.comp);
                        // Also store exact solved non-terminal board in S so Tree Learning learns it!
                        if !cur.is_terminal() {
                            self.slots[gi].tree.insert(cur, node);
                        }
                        if self.slots[gi].path.is_empty() {
                            // Root itself was resolved immediately (e.g. <= leaf_exact): expand its
                            // children exactly so Ordinal selection can pick a legal move!
                            if cur.is_terminal() {
                                let (samples, ex_cnt) =
                                    self.slots[gi].harvest_tree_samples(1, 59, self.min_visits);
                                stats.games_done += 1;
                                stats.harvested_nodes += samples.len();
                                stats.harvested_exact += ex_cnt;
                                completed.push(samples);
                                let ob = self.next_opening();
                                self.slots[gi].reset(ob);
                                continue;
                            }
                            // Expand root's children using exact solver so we can step move-by-move
                            let mut moves = cur.legal_moves();
                            let mut edges = Vec::new();
                            if moves == 0 {
                                let cb = cur.pass();
                                let sc = self.resolve_if_exact(cb, &mut stats).unwrap_or(0);
                                edges.push(ChildEdge {
                                    mv: PASS_MOVE,
                                    child: cb,
                                    val: -(sc as f32),
                                    comp: -score_sign(sc as f32),
                                    resolved: true,
                                    visits: 0,
                                });
                            } else {
                                while moves != 0 {
                                    let sq = moves.trailing_zeros() as u8;
                                    moves &= moves - 1;
                                    let cb = cur.play(sq);
                                    let sc = self.resolve_if_exact(cb, &mut stats).unwrap_or(0);
                                    edges.push(ChildEdge {
                                        mv: sq,
                                        child: cb,
                                        val: -(sc as f32),
                                        comp: -score_sign(sc as f32),
                                        resolved: true,
                                        visits: 0,
                                    });
                                }
                            }
                            let mut rnode = TreeNode {
                                val: nv,
                                comp: nc,
                                resolved: true,
                                total_visits: 1,
                                children: edges,
                            };
                            rnode.recompute(self.mode);
                            let (rv, rc, rr) = (rnode.val, rnode.comp, rnode.resolved);
                            self.slots[gi].tree.insert(cur, rnode);
                            let done = Self::unwind_and_advance(
                                &mut self.slots[gi],
                                rv,
                                rc,
                                rr,
                                self.mode,
                                self.iters_per_move,
                                self.min_visits,
                                self.ord_eps_min,
                                &mut self.global_resolved,
                                self.max_global_resolved,
                                &mut self.rng,
                            );
                            if let Some((samples, ex_cnt)) = done {
                                stats.games_done += 1;
                                stats.harvested_nodes += samples.len();
                                stats.harvested_exact += ex_cnt;
                                completed.push(samples);
                                let ob = self.next_opening();
                                self.slots[gi].reset(ob);
                            }
                            continue;
                        }
                        let done = Self::unwind_and_advance(
                            &mut self.slots[gi],
                            nv,
                            nc,
                            true,
                            self.mode,
                            self.iters_per_move,
                            self.min_visits,
                            self.ord_eps_min,
                            &mut self.global_resolved,
                            self.max_global_resolved,
                            &mut self.rng,
                        );
                        if let Some((samples, ex_cnt)) = done {
                            stats.games_done += 1;
                            stats.harvested_nodes += samples.len();
                            stats.harvested_exact += ex_cnt;
                            completed.push(samples);
                            let ob = self.next_opening();
                            self.slots[gi].reset(ob);
                        }
                        continue;
                    }

                    // Case C: Expand `cur` (generate children; batch non-exact/uncached children for GPU)
                    let mut moves = cur.legal_moves();
                    let mut edges: Vec<ChildEdge> = Vec::with_capacity(16);
                    let mut gpu_slots: Vec<(usize, usize)> = Vec::with_capacity(16);

                    if moves == 0 {
                        let cb = cur.pass();
                        if let Some(existing) = self.slots[gi].tree.get(&cb) {
                            edges.push(ChildEdge {
                                mv: PASS_MOVE,
                                child: cb,
                                val: -existing.val,
                                comp: -existing.comp,
                                resolved: existing.resolved,
                                visits: 0,
                            });
                        } else if let Some(sc) = self.resolve_if_exact(cb, &mut stats) {
                            let fv = sc as f32;
                            edges.push(ChildEdge {
                                mv: PASS_MOVE,
                                child: cb,
                                val: -fv,
                                comp: -score_sign(fv),
                                resolved: true,
                                visits: 0,
                            });
                        } else {
                            let gidx = gpu_boards.len();
                            gpu_boards.push(cb);
                            gpu_slots.push((0, gidx));
                            edges.push(ChildEdge {
                                mv: PASS_MOVE,
                                child: cb,
                                val: 0.0,
                                comp: 0,
                                resolved: false,
                                visits: 0,
                            });
                        }
                    } else {
                        while moves != 0 {
                            let sq = moves.trailing_zeros() as u8;
                            moves &= moves - 1;
                            let cb = cur.play(sq);
                            let eidx = edges.len();
                            if let Some(existing) = self.slots[gi].tree.get(&cb) {
                                edges.push(ChildEdge {
                                    mv: sq,
                                    child: cb,
                                    val: -existing.val,
                                    comp: -existing.comp,
                                    resolved: existing.resolved,
                                    visits: 0,
                                });
                            } else if let Some(sc) = self.resolve_if_exact(cb, &mut stats) {
                                let fv = sc as f32;
                                edges.push(ChildEdge {
                                    mv: sq,
                                    child: cb,
                                    val: -fv,
                                    comp: -score_sign(fv),
                                    resolved: true,
                                    visits: 0,
                                });
                            } else {
                                let gidx = gpu_boards.len();
                                gpu_boards.push(cb);
                                gpu_slots.push((eidx, gidx));
                                edges.push(ChildEdge {
                                    mv: sq,
                                    child: cb,
                                    val: 0.0,
                                    comp: 0,
                                    resolved: false,
                                    visits: 0,
                                });
                            }
                        }
                    }

                    if gpu_slots.is_empty() {
                        // Every child resolved/cached on CPU — insert immediately & keep descending!
                        let mut node = TreeNode {
                            val: 0.0,
                            comp: 0,
                            resolved: false,
                            total_visits: 0,
                            children: edges,
                        };
                        node.recompute(self.mode);
                        let (nv, nc, nr) = (node.val, node.comp, node.resolved);
                        if nr && self.mode == CompletionMode::Score {
                            self.cache_exact(cur, nv.round() as i32);
                        }
                        self.slots[gi].tree.insert(cur, node);
                        if nr {
                            let done = Self::unwind_and_advance(
                                &mut self.slots[gi],
                                nv,
                                nc,
                                true,
                                self.mode,
                                self.iters_per_move,
                                self.min_visits,
                                self.ord_eps_min,
                                &mut self.global_resolved,
                                self.max_global_resolved,
                                &mut self.rng,
                            );
                            if let Some((samples, ex_cnt)) = done {
                                stats.games_done += 1;
                                stats.harvested_nodes += samples.len();
                                stats.harvested_exact += ex_cnt;
                                completed.push(samples);
                                let ob = self.next_opening();
                                self.slots[gi].reset(ob);
                            }
                            continue;
                        }
                        // Descent DOES NOT STOP after expanding `cur`: immediately pick best unresolved child!
                        let chosen = self.slots[gi]
                            .tree
                            .get_mut(&cur)
                            .unwrap()
                            .pick_descent_child(self.mode);
                        if let Some(eidx) = chosen {
                            let next_b = self.slots[gi].tree[&cur].children[eidx].child;
                            self.slots[gi].path.push((cur, eidx));
                            self.slots[gi].cur = next_b;
                        }
                        continue;
                    } else {
                        self.slots[gi].pending = Some(PendingExpansion {
                            board: cur,
                            edges,
                            gpu_slots,
                        });
                        break;
                    }
                }

                if gpu_boards.len() >= self.max_gpu_batch {
                    break;
                }
            }

            if gpu_boards.is_empty() {
                continue;
            }

            // 2. Single batched GPU evaluation for all paused games!
            let preds = eval.eval_batch(&gpu_boards);
            stats.gpu_evals += gpu_boards.len();
            stats.gpu_batches += 1;

            // 3. Scatter GPU values into each paused game and immediately descend into best child!
            for gi in 0..self.slots.len() {
                let Some(mut pend) = self.slots[gi].pending.take() else {
                    continue;
                };
                for (eidx, gidx) in pend.gpu_slots {
                    let child_v = preds[gidx];
                    pend.edges[eidx].val = -child_v;
                    pend.edges[eidx].comp = 0;
                    pend.edges[eidx].resolved = false;
                }
                let cur = pend.board;
                let mut node = TreeNode {
                    val: 0.0,
                    comp: 0,
                    resolved: false,
                    total_visits: 0,
                    children: pend.edges,
                };
                node.recompute(self.mode);
                let (nv, nc, nr) = (node.val, node.comp, node.resolved);
                self.slots[gi].tree.insert(cur, node);

                if nr {
                    let done = Self::unwind_and_advance(
                        &mut self.slots[gi],
                        nv,
                        nc,
                        true,
                        self.mode,
                        self.iters_per_move,
                        self.min_visits,
                        self.ord_eps_min,
                        &mut self.global_resolved,
                        self.max_global_resolved,
                        &mut self.rng,
                    );
                    if let Some((samples, ex_cnt)) = done {
                        stats.games_done += 1;
                        stats.harvested_nodes += samples.len();
                        stats.harvested_exact += ex_cnt;
                        completed.push(samples);
                        let ob = self.next_opening();
                        self.slots[gi].reset(ob);
                    }
                } else if let Some(eidx) = self.slots[gi]
                    .tree
                    .get_mut(&cur)
                    .unwrap()
                    .pick_descent_child(self.mode)
                {
                    let next_b = self.slots[gi].tree[&cur].children[eidx].child;
                    self.slots[gi].path.push((cur, eidx));
                    self.slots[gi].cur = next_b;
                }
            }
        }

        (completed, stats)
    }
}

// ---------------------------------------------------------------------------
// Stratified Experience Replay (Algorithm 8, mu matches, duplication delta)
// ---------------------------------------------------------------------------

struct GameReplay {
    unlearned: Vec<(u64, u64, f32)>,
    learned: Vec<(u64, u64, f32)>,
    orig_len: usize,
}

struct StratifiedReplay {
    games: VecDeque<GameReplay>,
    mu: usize,
    delta: f64,
}

impl StratifiedReplay {
    fn new(mu: usize, delta: f64) -> Self {
        Self {
            games: VecDeque::with_capacity(mu + 1),
            mu: mu.max(1),
            delta: delta.max(0.1),
        }
    }

    fn push_game(&mut self, mut samples: Vec<(u64, u64, f32)>, rng: &mut StdRng) {
        if samples.is_empty() {
            return;
        }
        samples.shuffle(rng);
        let orig_len = samples.len();
        self.games.push_back(GameReplay {
            unlearned: samples,
            learned: Vec::with_capacity(orig_len),
            orig_len,
        });
        while self.games.len() > self.mu {
            self.games.pop_front();
        }
    }

    fn total_stored(&self) -> usize {
        self.games.iter().map(|g| g.orig_len).sum()
    }

    /// Sample one training round stratified across all stored games without replacement.
    /// When `games_added` new games were pushed, scales quota by `games_added` so each sample
    /// is learned `delta` times over its lifetime of `mu` games.
    fn sample_round(&mut self, games_added: usize, rng: &mut StdRng) -> Vec<(u64, u64, f32)> {
        let mut batch = Vec::new();
        let frac = (self.delta * (games_added.max(1) as f64)) / (self.mu as f64);
        for g in &mut self.games {
            let take = ((g.orig_len as f64) * frac).ceil() as usize;
            let take = take.min(g.orig_len * 4);
            for _ in 0..take {
                if g.unlearned.is_empty() {
                    std::mem::swap(&mut g.unlearned, &mut g.learned);
                    g.unlearned.shuffle(rng);
                }
                if let Some(item) = g.unlearned.pop() {
                    g.learned.push(item);
                    batch.push(item);
                }
            }
        }
        batch.shuffle(rng);
        batch
    }
}

// ---------------------------------------------------------------------------
// Iter 2 Anchor Streamer & Held-Out Test MAE Evaluator
// ---------------------------------------------------------------------------

struct PhaseTest {
    phase: usize,
    player: Vec<u64>,
    opponent: Vec<u64>,
    value: Vec<i16>,
}

fn load_test_capped(data_dir: &PathBuf, cap_per_phase: usize) -> Vec<PhaseTest> {
    let mut out = Vec::new();
    for phase in 0..60usize {
        let path = data_dir.join(format!("phase_{phase:02}")).join("test.rd");
        let Ok(mut f) = File::open(&path) else {
            continue;
        };
        let mut hdr = [0u8; 10];
        if f.read_exact(&mut hdr).is_err() || &hdr != b"RDGBBVAL1\n" {
            continue;
        }
        let file_len = f.metadata().unwrap().len() as usize;
        let total = (file_len - 10) / 18;
        let take = if cap_per_phase == 0 { total } else { total.min(cap_per_phase) };
        if take == 0 {
            continue;
        }
        let mut raw = vec![0u8; take * 18];
        f.read_exact(&mut raw).unwrap();
        let mut player = Vec::with_capacity(take);
        let mut opponent = Vec::with_capacity(take);
        let mut value = Vec::with_capacity(take);
        for ch in raw.chunks_exact(18) {
            player.push(u64::from_le_bytes(ch[0..8].try_into().unwrap()));
            opponent.push(u64::from_le_bytes(ch[8..16].try_into().unwrap()));
            value.push(i16::from_le_bytes(ch[16..18].try_into().unwrap()));
        }
        out.push(PhaseTest { phase, player, opponent, value });
    }
    out
}

fn eval_iter2_mae(eval: &mut GpuTrainer, tests: &[PhaseTest]) -> (f64, f64, f64) {
    let mut tot_abs = 0.0f64;
    let mut tot_sq = 0.0f64;
    let mut tot_n = 0usize;
    let mut mid_abs = 0.0f64;
    let mut mid_n = 0usize;
    let mut bbuf: Vec<Board> = Vec::with_capacity(1024);

    for ph in tests {
        let stones = ph.phase + 4;
        let empties = 64 - stones;
        let n = ph.player.len();
        let mut s = 0;
        while s < n {
            let b = (n - s).min(1024);
            bbuf.clear();
            for i in s..s + b {
                bbuf.push(Board { p: ph.player[i], o: ph.opponent[i] });
            }
            let preds = eval.eval_batch(&bbuf);
            for i in 0..b {
                let err = (preds[i] as f64) - (ph.value[s + i] as f64);
                let ae = err.abs();
                tot_abs += ae;
                tot_sq += err * err;
                tot_n += 1;
                if (31..=40).contains(&empties) {
                    mid_abs += ae;
                    mid_n += 1;
                }
            }
            s += b;
        }
    }
    let mae = if tot_n > 0 { tot_abs / (tot_n as f64) } else { 0.0 };
    let mid = if mid_n > 0 { mid_abs / (mid_n as f64) } else { 0.0 };
    let rmse = if tot_n > 0 { (tot_sq / (tot_n as f64)).sqrt() } else { 0.0 };
    (mae, mid, rmse)
}

struct AnchorStreams {
    files: Vec<(File, usize, u32)>, // (file, record_count, empties)
    raw_buf: Vec<u8>,
}

impl AnchorStreams {
    fn open(data_dir: &PathBuf) -> Self {
        let mut files = Vec::new();
        for phase in 0..60usize {
            let path = data_dir.join(format!("phase_{phase:02}")).join("train.rd");
            let Ok(mut f) = File::open(&path) else {
                continue;
            };
            let mut hdr = [0u8; 10];
            if f.read_exact(&mut hdr).is_err() || &hdr != b"RDGBBVAL1\n" {
                continue;
            }
            let len = f.metadata().unwrap().len() as usize;
            let n = (len - 10) / 18;
            if n > 0 {
                let empties = (60usize.saturating_sub(phase)) as u32;
                files.push((f, n, empties));
            }
        }
        Self { files, raw_buf: vec![0u8; 64 * 18] }
    }

    fn sample_batch(&mut self, count: usize, rng: &mut StdRng, out: &mut Vec<(u64, u64, f32)>) {
        if self.files.is_empty() || count == 0 {
            return;
        }
        let mut rem = count;
        while rem > 0 {
            let idx = rng.gen_range(0..self.files.len());
            let (ref mut f, total, _) = self.files[idx];
            let take = rem.min(64).min(total);
            let start = if total == take { 0 } else { rng.gen_range(0..=(total - take)) };
            f.seek(SeekFrom::Start(10 + (start as u64) * 18)).unwrap();
            let blen = take * 18;
            f.read_exact(&mut self.raw_buf[..blen]).unwrap();
            for ch in self.raw_buf[..blen].chunks_exact(18) {
                let p = u64::from_le_bytes(ch[0..8].try_into().unwrap());
                let o = u64::from_le_bytes(ch[8..16].try_into().unwrap());
                let v = i16::from_le_bytes(ch[16..18].try_into().unwrap()) as f32;
                out.push((p, o, v));
            }
            rem -= take;
        }
    }

    /// Sample random realistic non-terminal boards from `train.rd` with empties in `[min_emp, max_emp]`.
    fn sample_start_boards(
        &mut self,
        count: usize,
        min_emp: u32,
        max_emp: u32,
        rng: &mut StdRng,
    ) -> Vec<Board> {
        let elig: Vec<usize> = self
            .files
            .iter()
            .enumerate()
            .filter(|(_, (_, _, emp))| *emp >= min_emp && *emp <= max_emp)
            .map(|(i, _)| i)
            .collect();
        if elig.is_empty() || count == 0 {
            return Vec::new();
        }
        let mut out = Vec::with_capacity(count);
        let mut rec = [0u8; 18];
        let mut attempts = 0usize;
        while out.len() < count && attempts < count * 4 {
            attempts += 1;
            let idx = elig[rng.gen_range(0..elig.len())];
            let (ref mut f, total, _) = self.files[idx];
            let pos = rng.gen_range(0..total);
            f.seek(SeekFrom::Start(10 + (pos as u64) * 18)).unwrap();
            f.read_exact(&mut rec).unwrap();
            let b = Board {
                p: u64::from_le_bytes(rec[0..8].try_into().unwrap()),
                o: u64::from_le_bytes(rec[8..16].try_into().unwrap()),
            };
            if !b.is_terminal() {
                let mut bb = b;
                if bb.legal_moves() == 0 {
                    bb = bb.pass();
                }
                if !bb.is_terminal() {
                    out.push(bb);
                }
            }
        }
        out
    }
}

// ---------------------------------------------------------------------------
// 1-Ply Evaluator vs Edax 4.4 (Exact Same Protocol as bench_1ply)
// ---------------------------------------------------------------------------

struct EdaxClient {
    child: Child,
    stdin: ChildStdin,
    stdout: BufReader<ChildStdout>,
    dummy_book: String,
}

impl EdaxClient {
    fn spawn(edax_bin: &PathBuf, eval_file: &PathBuf, level: u32) -> Self {
        let dummy_book = format!("/tmp/edax_nobook_rl_{}_{}.dat", std::process::id(), level);
        let mut child = Command::new(edax_bin)
            .arg("-gtp")
            .arg("-q")
            .arg("-l")
            .arg(level.to_string())
            .arg("-n")
            .arg("1")
            .arg("-book-usage")
            .arg("off")
            .arg("-book-file")
            .arg(&dummy_book)
            .arg("-eval-file")
            .arg(eval_file)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::null())
            .spawn()
            .unwrap_or_else(|e| panic!("failed to spawn Edax: {e}"));
        let stdin = child.stdin.take().unwrap();
        let stdout = BufReader::new(child.stdout.take().unwrap());
        Self { child, stdin, stdout, dummy_book }
    }

    fn cmd(&mut self, line: &str) -> String {
        writeln!(self.stdin, "{line}").unwrap();
        self.stdin.flush().unwrap();
        let mut resp = String::new();
        loop {
            let mut l = String::new();
            let n = self.stdout.read_line(&mut l).unwrap();
            assert!(n > 0, "Edax exited unexpectedly on `{line}`");
            let trimmed = l.trim_end_matches(&['\r', '\n'][..]);
            if trimmed.is_empty() {
                if !resp.is_empty() {
                    break;
                }
                continue;
            }
            if !resp.is_empty() {
                resp.push('\n');
            }
            resp.push_str(trimmed);
        }
        assert!(resp.starts_with('='), "Edax GTP error on `{line}`: {resp}");
        resp.trim_start_matches('=').trim().to_string()
    }

    fn new_game(&mut self) {
        self.cmd("clear_board");
    }

    fn play(&mut self, black: bool, sq: u8) {
        let color = if black { "b" } else { "w" };
        self.cmd(&format!("play {color} {}", format_coord(sq)));
    }

    fn genmove(&mut self, black: bool) -> u8 {
        let color = if black { "b" } else { "w" };
        let resp = self.cmd(&format!("genmove {color}"));
        if resp.eq_ignore_ascii_case("pass") {
            PASS_MOVE
        } else {
            parse_coord(&resp).unwrap_or_else(|| panic!("bad Edax move `{resp}`"))
        }
    }
}

impl Drop for EdaxClient {
    fn drop(&mut self) {
        let _ = writeln!(self.stdin, "quit");
        let _ = self.stdin.flush();
        let _ = self.child.wait();
        let _ = std::fs::remove_file(&self.dummy_book);
    }
}

struct EdaxEvalResult {
    win_pct: f64,
    pair_pct: f64,
    avg_diff: f64,
    w: usize,
    d: usize,
    l: usize,
}

fn eval_1ply_vs_edax<E: BatchEval>(
    eval: &mut E,
    edax_bin: &PathBuf,
    edax_eval: &PathBuf,
    xot_seqs: &[String],
    level: u32,
    pairs: usize,
) -> EdaxEvalResult {
    let mut edax = EdaxClient::spawn(edax_bin, edax_eval, level);
    let mut g_w = 0usize;
    let mut g_d = 0usize;
    let mut g_l = 0usize;
    let mut p_w = 0usize;
    let mut p_d = 0usize;
    let mut p_l = 0usize;
    let mut sum_diff = 0i64;

    for pi in 0..pairs.min(xot_seqs.len()) {
        let seq = &xot_seqs[pi];
        let mut pair_sum = 0i32;
        for &ai_black in &[true, false] {
            edax.new_game();
            let mut board = Board::initial();
            let mut btm = true;
            for pair in seq.trim().as_bytes().chunks_exact(2) {
                let s = std::str::from_utf8(pair).unwrap();
                if board.legal_moves() == 0 {
                    edax.play(btm, PASS_MOVE);
                    board = board.pass();
                    btm = !btm;
                }
                let sq = parse_coord(s).unwrap();
                edax.play(btm, sq);
                board = board.play(sq);
                btm = !btm;
            }
            while !board.is_terminal() {
                if board.legal_moves() == 0 {
                    edax.play(btm, PASS_MOVE);
                    board = board.pass();
                    btm = !btm;
                    continue;
                }
                let mv = if btm == ai_black {
                    let mut m = board.legal_moves();
                    let mut mvs = Vec::with_capacity(16);
                    let mut cbs = Vec::with_capacity(16);
                    while m != 0 {
                        let sq = m.trailing_zeros() as u8;
                        m &= m - 1;
                        mvs.push(sq);
                        cbs.push(board.play(sq));
                    }
                    if mvs.len() == 1 {
                        mvs[0]
                    } else {
                        let vals = eval.eval_batch(&cbs);
                        let mut best_i = 0;
                        let mut best_v = f32::NEG_INFINITY;
                        for (i, &cv) in vals.iter().enumerate() {
                            let v = -cv;
                            if v > best_v {
                                best_v = v;
                                best_i = i;
                            }
                        }
                        mvs[best_i]
                    }
                } else {
                    edax.genmove(btm)
                };
                if btm == ai_black {
                    edax.play(btm, mv);
                }
                board = board.play(mv);
                btm = !btm;
            }
            let sc = board.terminal_score();
            let ai_diff = if btm == ai_black { sc } else { -sc };
            pair_sum += ai_diff;
            sum_diff += ai_diff as i64;
            if ai_diff > 0 {
                g_w += 1;
            } else if ai_diff < 0 {
                g_l += 1;
            } else {
                g_d += 1;
            }
        }
        if pair_sum > 0 {
            p_w += 1;
        } else if pair_sum < 0 {
            p_l += 1;
        } else {
            p_d += 1;
        }
    }

    let tot_g = (g_w + g_d + g_l).max(1) as f64;
    let tot_p = (p_w + p_d + p_l).max(1) as f64;
    EdaxEvalResult {
        win_pct: 100.0 * ((g_w as f64) + 0.5 * (g_d as f64)) / tot_g,
        pair_pct: 100.0 * ((p_w as f64) + 0.5 * (p_d as f64)) / tot_p,
        avg_diff: (sum_diff as f64) / tot_g,
        w: g_w,
        d: g_d,
        l: g_l,
    }
}

// ---------------------------------------------------------------------------
// Unit Self-Tests (Pure CPU — verifies Descent exactness, Ordinal, Replay)
// ---------------------------------------------------------------------------

struct MockEval;
impl BatchEval for MockEval {
    fn eval_batch(&mut self, boards: &[Board]) -> Vec<f32> {
        const CORNERS: u64 = 0x8100_0000_0000_0081;
        boards
            .iter()
            .map(|b| {
                let my_mob = legal_moves_bb(b.p, b.o).count_ones() as f32;
                let op_mob = legal_moves_bb(b.o, b.p).count_ones() as f32;
                let my_c = (b.p & CORNERS).count_ones() as f32;
                let op_c = (b.o & CORNERS).count_ones() as f32;
                (my_mob - op_mob) * 1.5 + (my_c - op_c) * 10.0
            })
            .collect()
    }
}

fn sample_pure_random_boards(count: usize, min_emp: u32, max_emp: u32, rng: &mut StdRng) -> Vec<Board> {
    let lo = min_emp.clamp(2, 58);
    let hi = max_emp.clamp(lo, 58);
    let mut out = Vec::with_capacity(count);
    while out.len() < count {
        let target_emp = rng.gen_range(lo..=hi);
        let mut b = Board::initial();
        while b.empties() > target_emp && !b.is_terminal() {
            let legal = b.legal_moves();
            if legal == 0 {
                b = b.pass();
                continue;
            }
            let n_moves = legal.count_ones();
            let pick = rng.gen_range(0..n_moves);
            let mut m = legal;
            for _ in 0..pick {
                m &= m - 1;
            }
            let sq = m.trailing_zeros() as u8;
            b = b.play(sq);
        }
        if !b.is_terminal() && b.empties() >= lo && b.empties() <= hi {
            out.push(b);
        }
    }
    out
}

fn run_self_test() {
    println!("=== rl_descent CPU self-test ===");
    // 1. Verify Completed Descent finds exact minimax score on a 7-empty endgame board
    let (mut b, _) = Board::from_xot_seq("f5d6c4d3c2b3b4b5").unwrap();
    while b.empties() > 7 && !b.is_terminal() {
        let m = b.legal_moves();
        b = if m == 0 { b.pass() } else { b.play(m.trailing_zeros() as u8) };
    }
    let mut exact = EndgameSolver::new(18);
    let ref_score = exact.solve_score(b);

    // Run pure Descent (leaf_exact = 0, so it actually expands all the way to terminals!)
    let mut runner = DescentRunner::new(
        1,
        vec![b],
        Vec::new(),
        0.0,
        CompletionMode::Score,
        5000,
        0,
        1,
        1.0, // greedy
        64,
        42,
    );
    let mut eval = MockEval;
    let (games, stats) = runner.generate_games(&mut eval, 1);
    assert_eq!(games.len(), 1);
    let root_sample = games[0]
        .iter()
        .find(|&&(p, o, _)| p == b.p && o == b.o)
        .expect("root state must be harvested in Tree Learning");
    assert!(
        (root_sample.2 - (ref_score as f32)).abs() < 1e-4,
        "Descent exact root score mismatch: got {}, expected {}",
        root_sample.2,
        ref_score
    );
    println!(
        "  1. Completed Descent(Score) exact 7-empty verification: root={:+.1} == exact {:+} ({} nodes harvested, {} GPU batches) OK",
        root_sample.2, ref_score, stats.harvested_nodes, stats.gpu_batches
    );

    // 2. Verify multi-game lockstep batching (8 parallel games with EndgameSolver leaf_exact=8)
    let ops = vec![
        Board::from_xot_seq("f5d6c4d3c2b3b4b5").unwrap().0,
        Board::from_xot_seq("f5f4g3g6f3g4e3e2").unwrap().0,
        Board::from_xot_seq("f5f6d3c5d6c7b5e3").unwrap().0,
        Board::from_xot_seq("f5f6d3c5c6e3c4b4").unwrap().0,
    ];
    let mut runner8 = DescentRunner::new(
        8,
        ops,
        Vec::new(),
        0.0,
        CompletionMode::Score,
        4,
        8,
        2,
        0.0,
        128,
        123,
    );
    let (games8, stats8) = runner8.generate_games(&mut eval, 8);
    assert_eq!(games8.len(), 8);
    let avg_b = (stats8.gpu_evals as f64) / (stats8.gpu_batches.max(1) as f64);
    println!(
        "  2. 8-game lockstep Descent(iters=4, leaf_exact=8, min_visits=2): {} games, {} nodes harvested ({} exact), {} evals / {} batches (avg B={:.1}), {} exact solves OK",
        stats8.games_done, stats8.harvested_nodes, stats8.harvested_exact, stats8.gpu_evals, stats8.gpu_batches, avg_b, stats8.exact_solves
    );

    // 3. Verify Stratified Experience Replay maintains exact stratification & duplication
    let mut rng = StdRng::seed_from_u64(7);
    let mut replay = StratifiedReplay::new(4, 3.0);
    for g in games8.into_iter().take(4) {
        replay.push_game(g, &mut rng);
    }
    let stored = replay.total_stored();
    let sampled = replay.sample_round(4, &mut rng);
    assert!(sampled.len() >= stored * 2, "expected ~3x duplication, got {} vs {}", sampled.len(), stored);
    println!(
        "  3. Stratified Experience Replay(mu=4, delta=3): stored={}, sampled_round={} OK",
        stored, sampled.len()
    );

    // 4. Verify Ordinal Distribution bounds & uniformity at eps_min=0
    let test_node = TreeNode {
        val: 10.0,
        comp: 0,
        resolved: false,
        total_visits: 1,
        children: (0..4u8)
            .map(|i| ChildEdge {
                mv: i,
                child: Board::initial(),
                val: (10 - (i as i32) * 3) as f32,
                comp: 0,
                resolved: false,
                visits: 1,
            })
            .collect(),
    };
    let mut counts = [0usize; 4];
    for _ in 0..4000 {
        let mv = select_ordinal_move(&test_node, CompletionMode::Score, 0.0, &mut rng);
        counts[mv as usize] += 1;
    }
    assert!(counts[0] > counts[1] && counts[1] > counts[2] && counts[2] > counts[3]);
    println!("  4. Ordinal Distribution rank counts (4000 draws, U[0,1]): {:?} OK", counts);

    // 5. Verify pure-random playout start board generator
    let rboards = sample_pure_random_boards(64, 12, 52, &mut rng);
    assert_eq!(rboards.len(), 64);
    let (mut emin, mut emax) = (64u32, 0u32);
    for b in &rboards {
        assert!(!b.is_terminal());
        assert_eq!(b.p & b.o, 0);
        let e = b.empties();
        assert!((12..=52).contains(&e));
        emin = emin.min(e);
        emax = emax.max(e);
    }
    println!("  5. Pure-random playout generator (64 boards, emp={}..={}) OK", emin, emax);

    println!("ALL RL_DESCENT SELF-TESTS PASSED!");
}

// ---------------------------------------------------------------------------
// CLI & Main RL Loop
// ---------------------------------------------------------------------------

#[derive(Parser)]
struct Args {
    /// Run pure CPU unit tests and exit
    #[arg(long)]
    self_test: bool,
    /// Initial LineTableNet v2/v3 weights (.ltv2 or .ltv3)
    #[arg(long, default_value = "local/models/linetable_v3_c256_b8_all60_150k.ltv3")]
    load: PathBuf,
    /// Path to save best RL checkpoint (.ltv2 or .ltv3)
    #[arg(long, default_value = "local/models/linetable_v3_rl_best.ltv3")]
    save: PathBuf,
    /// Path to save latest RL checkpoint after every cycle (.ltv2 or .ltv3)
    #[arg(long, default_value = "local/models/linetable_v3_rl_latest.ltv3")]
    save_latest: PathBuf,
    /// XOT openings file (first 20 used for Edax eval, rest for self-play diversity)
    #[arg(long, default_value = "/home/azure/dev/deft-reversi/local/openings/xot/openingslarge.txt")]
    openings: PathBuf,
    /// Iter 2 dataset directory (for held-out MAE tracking & optional anchor mixing)
    #[arg(long, default_value = "/home/azure/dev/deft-reversi/local/datasets/2026-12-13_selfplay-v24-iter2-w03")]
    data: PathBuf,
    /// Edax 4.4 binary path
    #[arg(long, default_value = "/home/azure/dev/edax-reversi/bin/lEdax-x86-64-v3")]
    edax_bin: PathBuf,
    /// Edax eval.dat path
    #[arg(long, default_value = "/home/azure/dev/edax-reversi/bin/data/eval.dat")]
    edax_eval: PathBuf,
    /// Number of RL cycles
    #[arg(long, default_value_t = 10)]
    cycles: usize,
    /// Parallel self-play games running in lockstep
    #[arg(long, default_value_t = 32)]
    parallel_games: usize,
    /// Completed games generated per RL cycle
    #[arg(long, default_value_t = 64)]
    games_per_cycle: usize,
    /// Descent iterations per move during self-play
    #[arg(long, default_value_t = 16)]
    iters_per_move: usize,
    /// Exact EndgameSolver depth threshold (empties <= leaf_exact)
    #[arg(long, default_value_t = 10)]
    leaf_exact: u32,
    /// Minimum Descent backup visits to harvest an unresolved internal node (exact nodes always kept)
    #[arg(long, default_value_t = 1)]
    min_visits: u32,
    /// Probability of starting a self-play game from a random start board (Iter 2 or --pure-random-start)
    #[arg(long, default_value_t = 0.0)]
    random_start_prob: f64,
    /// Generate random start boards by playing purely random legal moves from initial board (no Iter 2 dependency)
    #[arg(long)]
    pure_random_start: bool,
    /// Min empties for random-start boards
    #[arg(long, default_value_t = 14)]
    random_start_min_emp: u32,
    /// Max empties for random-start boards
    #[arg(long, default_value_t = 48)]
    random_start_max_emp: u32,
    /// Completion mode: `score` (unbiased disc-diff) or `wdl` (paper Alg 11)
    #[arg(long, default_value = "score")]
    completion_mode: String,
    /// Lower bound of Uniform(eps_min, 1.0) for Ordinal Distribution (0.0 = exact paper)
    #[arg(long, default_value_t = 0.0)]
    ord_eps_min: f64,
    /// Replay buffer capacity in matches (paper mu=100)
    #[arg(long, default_value_t = 128)]
    replay_mu: usize,
    /// Stratified replay duplication factor (paper delta=3)
    #[arg(long, default_value_t = 3.0)]
    replay_delta: f64,
    /// Max training steps per RL cycle (cap to keep cycle time bounded)
    #[arg(long, default_value_t = 600)]
    max_train_steps: usize,
    /// Training batch size
    #[arg(long, default_value_t = 1024)]
    train_batch: usize,
    /// Max GPU batch size during Descent self-play
    #[arg(long, default_value_t = 256)]
    infer_batch: usize,
    /// Fraction of each training minibatch anchored from Iter 2 train.rd (0.0 = pure Tree Learning)
    #[arg(long, default_value_t = 0.0)]
    anchor_ratio: f64,
    /// Learning rate for embedding tables
    #[arg(long, default_value_t = 3e-4)]
    lr_emb: f32,
    /// Learning rate for dense parameters
    #[arg(long, default_value_t = 1.5e-4)]
    lr_dense: f32,
    /// Linear LR warmup steps at start of RL (prevents Adam moment-0 jump)
    #[arg(long, default_value_t = 150)]
    warmup_steps: usize,
    /// Huber delta
    #[arg(long, default_value_t = 2.0)]
    huber_delta: f32,
    /// Number of XOT pairs for 1-ply Edax evaluation per cycle (20 = 40 games)
    #[arg(long, default_value_t = 20)]
    eval_pairs: usize,
    /// Cap per phase for fast Iter 2 MAE tracking
    #[arg(long, default_value_t = 1000)]
    eval_mae_cap: usize,
    /// Also include Edax L8 in every cycle's 1-ply eval
    #[arg(long)]
    eval_l8: bool,
    /// Use FP32 instead of BF16
    #[arg(long)]
    fp32: bool,
    #[arg(long, default_value_t = 20261220)]
    seed: u64,
}

fn main() {
    let args = Args::parse();
    if args.self_test {
        run_self_test();
        return;
    }

    let mode = match args.completion_mode.to_ascii_lowercase().as_str() {
        "score" => CompletionMode::Score,
        "wdl" => CompletionMode::Wdl,
        other => panic!("--completion-mode must be `score` or `wdl`, got `{other}`"),
    };

    // Load XOT openings (keep first `eval_pairs` strictly held out for Edax evaluation,
    // use remaining thousands of XOT openings + initial board for self-play!)
    let f = File::open(&args.openings)
        .unwrap_or_else(|e| panic!("failed to open {}: {e}", args.openings.display()));
    let xot_seqs: Vec<String> = BufReader::new(f)
        .lines()
        .map(|l| l.unwrap().trim().to_string())
        .filter(|l| !l.is_empty())
        .collect();
    let eval_seqs: Vec<String> = xot_seqs.iter().take(args.eval_pairs).cloned().collect();
    let mut train_openings: Vec<Board> = Vec::new();
    train_openings.push(Board::initial());
    for seq in xot_seqs.iter().skip(args.eval_pairs.max(50)) {
        if let Ok((b, _)) = Board::from_xot_seq(seq) {
            if !b.is_terminal() {
                train_openings.push(b);
            }
        }
    }

    let max_b = args.train_batch.max(args.infer_batch).max(1024);
    let (mut gpu, hdr) = GpuTrainer::new(&args.load, max_b, !args.fp32, args.seed);
    println!(
        "=== Athénan Completed Descent + Tree Learning RL (LineTableNet {}) ===\n\
         Model: C_emb={}, C={}, Blocks={}, Heads={}, init_step={}, bf16={} ({})\n\
         Config: cycles={}, parallel_games={}, games/cycle={}, iters/mv={}, leaf_exact={}, min_visits={}, mode={:?}\n\
         Start: random_start_prob={:.2} (pure_random={}, emp={}..={}) | Replay: mu={}, delta={:.1}, ord_eps_min={:.2}, anchor_ratio={:.2}\n\
         Optim: lr_emb={:.1e}, lr_dense={:.1e}, warmup={} | Openings: {} XOT + {} held-out eval pairs",
        hdr.version.label(),
        hdr.c_emb,
        hdr.c,
        hdr.n_blocks,
        hdr.n_heads,
        hdr.step,
        !args.fp32,
        args.load.display(),
        args.cycles,
        args.parallel_games,
        args.games_per_cycle,
        args.iters_per_move,
        args.leaf_exact,
        args.min_visits,
        mode,
        args.random_start_prob,
        args.pure_random_start,
        args.random_start_min_emp,
        args.random_start_max_emp,
        args.replay_mu,
        args.replay_delta,
        args.ord_eps_min,
        args.anchor_ratio,
        args.lr_emb,
        args.lr_dense,
        args.warmup_steps,
        train_openings.len(),
        eval_seqs.len()
    );

    let tests = load_test_capped(&args.data, args.eval_mae_cap);
    let mut anchors = if args.anchor_ratio > 0.0 || (args.random_start_prob > 0.0 && !args.pure_random_start) {
        Some(AnchorStreams::open(&args.data))
    } else {
        None
    };

    // Baseline Cycle 0 evaluation!
    let t_global = Instant::now();
    let (mae0, mid0, rmse0) = eval_iter2_mae(&mut gpu, &tests);
    let l4_0 = eval_1ply_vs_edax(&mut gpu, &args.edax_bin, &args.edax_eval, &eval_seqs, 4, args.eval_pairs);
    let l6_0 = eval_1ply_vs_edax(&mut gpu, &args.edax_bin, &args.edax_eval, &eval_seqs, 6, args.eval_pairs);
    let l8_str0 = if args.eval_l8 {
        let l8 = eval_1ply_vs_edax(&mut gpu, &args.edax_bin, &args.edax_eval, &eval_seqs, 8, args.eval_pairs);
        format!(" | L8={:5.1}%({:+5.1})", l8.win_pct, l8.avg_diff)
    } else {
        String::new()
    };
    let mut best_score = 0.5 * (l4_0.win_pct + l6_0.win_pct);
    println!(
        "[CYCLE  0 BASELINE] Iter2 MAE={:.4} (e31..40={:.4}, RMSE={:.4}) | 1-ply L4={:5.1}% ({}-{}-{}, {:+5.2}, pair {:4.1}%) | L6={:5.1}% ({}-{}-{}, {:+5.2}, pair {:4.1}%){}",
        mae0, mid0, rmse0,
        l4_0.win_pct, l4_0.w, l4_0.d, l4_0.l, l4_0.avg_diff, l4_0.pair_pct,
        l6_0.win_pct, l6_0.w, l6_0.d, l6_0.l, l6_0.avg_diff, l6_0.pair_pct,
        l8_str0
    );
    let _ = std::io::stdout().flush();

    let mut rng = StdRng::seed_from_u64(args.seed ^ 0x1234_5678);
    let init_random_starts = if args.random_start_prob > 0.0 {
        if args.pure_random_start {
            sample_pure_random_boards(
                (args.games_per_cycle + args.parallel_games) * 2,
                args.random_start_min_emp,
                args.random_start_max_emp,
                &mut rng,
            )
        } else {
            anchors
                .as_mut()
                .map(|a| {
                    a.sample_start_boards(
                        (args.games_per_cycle + args.parallel_games) * 2,
                        args.random_start_min_emp,
                        args.random_start_max_emp,
                        &mut rng,
                    )
                })
                .unwrap_or_default()
        }
    } else {
        Vec::new()
    };
    let mut runner = DescentRunner::new(
        args.parallel_games,
        train_openings,
        init_random_starts,
        args.random_start_prob,
        mode,
        args.iters_per_move,
        args.leaf_exact,
        args.min_visits,
        args.ord_eps_min,
        args.infer_batch,
        args.seed ^ 0xA5A5_5A5A,
    );
    let mut replay = StratifiedReplay::new(args.replay_mu, args.replay_delta);
    let mut total_steps = 0usize;
    let mut total_games = 0usize;
    let mut total_nodes = 0usize;

    let mut pl_b = vec![0u64; args.train_batch];
    let mut op_b = vec![0u64; args.train_batch];
    let mut tg_b = vec![0.0f32; args.train_batch];

    for cycle in 1..=args.cycles {
        // Refill random start boards every cycle (pure random playouts or Iter 2 train.rd)
        if args.random_start_prob > 0.0 {
            if args.pure_random_start {
                let starts = sample_pure_random_boards(
                    (args.games_per_cycle + args.parallel_games) * 2,
                    args.random_start_min_emp,
                    args.random_start_max_emp,
                    &mut rng,
                );
                runner.set_random_starts(starts);
            } else if let Some(ref mut anc) = anchors {
                let starts = anc.sample_start_boards(
                    (args.games_per_cycle + args.parallel_games) * 2,
                    args.random_start_min_emp,
                    args.random_start_max_emp,
                    &mut rng,
                );
                runner.set_random_starts(starts);
            }
        }
        // 1. Self-play Completed Descent + Tree Learning harvest
        let t_sp = Instant::now();
        let (games, sp_stats) = runner.generate_games(&mut gpu, args.games_per_cycle);
        let sp_sec = t_sp.elapsed().as_secs_f64();
        let sp_eps = (sp_stats.gpu_evals as f64) / sp_sec.max(1e-6);
        let avg_b = (sp_stats.gpu_evals as f64) / (sp_stats.gpu_batches.max(1) as f64);
        total_games += sp_stats.games_done;
        total_nodes += sp_stats.harvested_nodes;

        for g in games {
            replay.push_game(g, &mut rng);
        }

        // 2. Stratified Experience Replay sampling + GPU training steps
        let t_tr = Instant::now();
        let mut samples = replay.sample_round(args.games_per_cycle, &mut rng);
        let max_samples = args.max_train_steps * args.train_batch;
        if samples.len() > max_samples {
            samples.truncate(max_samples);
        }

        let n_anchor_per_batch = ((args.train_batch as f64) * args.anchor_ratio.clamp(0.0, 0.9)).round() as usize;
        let n_rl_per_batch = args.train_batch - n_anchor_per_batch;
        let n_steps = samples.len() / n_rl_per_batch.max(1);

        let mut loss_sum = 0.0f64;
        let mut mae_sum = 0.0f64;
        let mut anchor_buf: Vec<(u64, u64, f32)> = Vec::with_capacity(n_anchor_per_batch);

        for s in 0..n_steps {
            let base = s * n_rl_per_batch;
            for i in 0..n_rl_per_batch {
                let (p, o, v) = samples[base + i];
                pl_b[i] = p;
                op_b[i] = o;
                tg_b[i] = v;
            }
            if n_anchor_per_batch > 0 {
                anchor_buf.clear();
                if let Some(ref mut anc) = anchors {
                    anc.sample_batch(n_anchor_per_batch, &mut rng, &mut anchor_buf);
                }
                for (i, &(p, o, v)) in anchor_buf.iter().enumerate() {
                    pl_b[n_rl_per_batch + i] = p;
                    op_b[n_rl_per_batch + i] = o;
                    tg_b[n_rl_per_batch + i] = v;
                }
            }
            total_steps += 1;
            let warm = if args.warmup_steps > 0 && total_steps <= args.warmup_steps {
                (total_steps as f32) / (args.warmup_steps as f32)
            } else {
                1.0
            };
            let (loss, mae) = gpu.train_step(
                &pl_b,
                &op_b,
                &tg_b,
                args.lr_emb * warm,
                args.lr_dense * warm,
                args.huber_delta,
            );
            loss_sum += loss as f64;
            mae_sum += mae as f64;
        }
        let tr_sec = t_tr.elapsed().as_secs_f64();
        let avg_loss = if n_steps > 0 { loss_sum / (n_steps as f64) } else { 0.0 };
        let avg_mae = if n_steps > 0 { mae_sum / (n_steps as f64) } else { 0.0 };

        // 3. Evaluate 1-ply vs Edax L4/L6 (+L8) & Iter 2 MAE
        let t_ev = Instant::now();
        let (mae, mid, rmse) = eval_iter2_mae(&mut gpu, &tests);
        let l4 = eval_1ply_vs_edax(&mut gpu, &args.edax_bin, &args.edax_eval, &eval_seqs, 4, args.eval_pairs);
        let l6 = eval_1ply_vs_edax(&mut gpu, &args.edax_bin, &args.edax_eval, &eval_seqs, 6, args.eval_pairs);
        let l8_str = if args.eval_l8 {
            let l8 = eval_1ply_vs_edax(&mut gpu, &args.edax_bin, &args.edax_eval, &eval_seqs, 8, args.eval_pairs);
            format!(" | L8={:5.1}%({:+5.1})", l8.win_pct, l8.avg_diff)
        } else {
            String::new()
        };
        let ev_sec = t_ev.elapsed().as_secs_f64();

        gpu.save(&args.save_latest);
        let score = 0.5 * (l4.win_pct + l6.win_pct);
        let best_tag = if score > best_score {
            best_score = score;
            gpu.save(&args.save);
            " [SAVED BEST]"
        } else {
            ""
        };

        println!(
            "[CYCLE {:2}/{}] sp={:.1}s ({}g, {} nodes [ex={}], {:.1}k ev/s B={:.0}, exact={}, cache={}) | tr={:.1}s ({} st, rl_mae={:.3}, hub={:.3}, buf={}) | ev={:.1}s | elapsed={:.0}s\n\
             >>> Iter2 MAE={:.4} (e31..40={:.4}, RMSE={:.4}) | 1-ply L4={:5.1}% ({}-{}-{}, {:+5.2}, pair {:4.1}%) | L6={:5.1}% ({}-{}-{}, {:+5.2}, pair {:4.1}%){}{}",
            cycle,
            args.cycles,
            sp_sec,
            sp_stats.games_done,
            sp_stats.harvested_nodes,
            sp_stats.harvested_exact,
            sp_eps / 1000.0,
            avg_b,
            sp_stats.exact_solves,
            sp_stats.cache_hits,
            tr_sec,
            n_steps,
            avg_mae,
            avg_loss,
            replay.total_stored(),
            ev_sec,
            t_global.elapsed().as_secs_f64(),
            mae,
            mid,
            rmse,
            l4.win_pct, l4.w, l4.d, l4.l, l4.avg_diff, l4.pair_pct,
            l6.win_pct, l6.w, l6.d, l6.l, l6.avg_diff, l6.pair_pct,
            l8_str,
            best_tag,
        );
        let _ = std::io::stdout().flush();
    }

    println!(
        "\n=== RL Pilot Finished ===\nTotal games: {}, Total Tree Learning nodes: {}, Total train steps: {}, Best 1-ply avg(L4,L6): {:.1}% (saved to {})",
        total_games,
        total_nodes,
        total_steps,
        best_score,
        args.save.display()
    );
}
