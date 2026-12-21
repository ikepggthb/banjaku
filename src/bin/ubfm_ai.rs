//! LineTableNet + Unbounded Best-First Minimax with Safe Decision (UBFM_s)
//!
//! Implements Cohen-Solal (2020) UBFM_s with Completion + DAG Transposition Table
//! backed by native HIP+WMMA LineTableNet GPU batched leaf-children evaluation,
//! plus a GTP interface and an automated OLIVAW-protocol XOT match runner vs Edax 4.4.

use clap::{Parser, Subcommand};
use std::collections::HashMap;
use std::ffi::{c_void, CString};
use std::fs::File;
use std::io::{BufRead, BufReader, Read, Write};
use std::path::PathBuf;
use std::process::{Child, ChildStdin, ChildStdout, Command, Stdio};
use std::sync::{mpsc, Arc, Mutex};
use std::time::Instant;

// ---------------------------------------------------------------------------
// Native HIP LineTableNet FFI
// ---------------------------------------------------------------------------

unsafe extern "C" {
    fn lt_create(
        max_b: i32,
        c_emb: i32,
        c: i32,
        n_blocks: i32,
        use_corners: i32,
        use_bf16: i32,
        seed: u64,
    ) -> *mut c_void;
    fn lt_destroy(ctx: *mut c_void);
    fn lt_load_weights(ctx: *mut c_void, path: *const std::ffi::c_char) -> i32;
    fn lt_eval_batch(
        ctx: *mut c_void,
        player: *const u64,
        opponent: *const u64,
        sym_ids: *const u8,
        b: i32,
        pred_out: *mut f32,
    );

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
    fn ltv2_eval_batch(
        ctx: *mut c_void,
        player: *const u64,
        opponent: *const u64,
        sym_ids: *const u8,
        b: i32,
        pred_out: *mut f32,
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
    fn ltv3_eval_batch(
        ctx: *mut c_void,
        player: *const u64,
        opponent: *const u64,
        sym_ids: *const u8,
        b: i32,
        pred_out: *mut f32,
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
    fn ltv4_eval_batch(
        ctx: *mut c_void,
        player: *const u64,
        opponent: *const u64,
        sym_ids: *const u8,
        b: i32,
        pred_out: *mut f32,
    );
}

// ---------------------------------------------------------------------------
// Exact Othello Bitboard (matches phase_00/train.rd & linetable.hip)
//   sq = r * 8 + c, r in 0..8 (ranks 1..8), c in 0..8 (files a..h)
// ---------------------------------------------------------------------------

pub const PASS_MOVE: u8 = 64;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Board {
    pub p: u64, // side to move
    pub o: u64, // opponent
}

impl Board {
    pub fn initial() -> Self {
        // Black (p) at e4 (28), d5 (35); White (o) at d4 (27), e5 (36)
        Self {
            p: 0x0000_0008_1000_0000,
            o: 0x0000_0010_0800_0000,
        }
    }

    #[inline]
    pub fn empties(self) -> u32 {
        64 - (self.p | self.o).count_ones()
    }

    #[inline]
    pub fn legal_moves(self) -> u64 {
        legal_moves_bb(self.p, self.o)
    }

    #[inline]
    pub fn is_terminal(self) -> bool {
        legal_moves_bb(self.p, self.o) == 0 && legal_moves_bb(self.o, self.p) == 0
    }

    /// Standard Othello terminal score (empty squares awarded to winner, even in [-64, +64]).
    #[inline]
    pub fn terminal_score(self) -> f32 {
        let my = self.p.count_ones() as i32;
        let opp = self.o.count_ones() as i32;
        let emp = 64 - my - opp;
        let diff = if my > opp {
            my - opp + emp
        } else if opp > my {
            my - opp - emp
        } else {
            0
        };
        diff as f32
    }

    #[inline]
    pub fn pass(self) -> Self {
        Self { p: self.o, o: self.p }
    }

    #[inline]
    pub fn play(self, sq: u8) -> Self {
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

    pub fn from_xot_seq(seq: &str) -> Result<(Self, bool), String> {
        let mut b = Self::initial();
        let mut black_to_move = true;
        let bytes = seq.trim().as_bytes();
        if bytes.len() % 2 != 0 {
            return Err(format!("odd-length opening sequence: {seq}"));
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
            // Handle implicit pass in XOT sequences if needed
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
pub fn legal_moves_bb(p: u64, o: u64) -> u64 {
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

    let mv = o;
    t = mv & (p << 8);
    t |= mv & (t << 8);
    t |= mv & (t << 8);
    t |= mv & (t << 8);
    t |= mv & (t << 8);
    t |= mv & (t << 8);
    moves |= empty & (t << 8);

    t = mv & (p >> 8);
    t |= mv & (t >> 8);
    t |= mv & (t >> 8);
    t |= mv & (t >> 8);
    t |= mv & (t >> 8);
    t |= mv & (t >> 8);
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
pub fn flips_bb(p: u64, o: u64, m: u64) -> u64 {
    let mut fl = 0u64;
    let masked = o & 0x7e7e_7e7e_7e7e_7e7e;

    // +1 (East)
    let mut t = masked & (m << 1);
    t |= masked & (t << 1);
    t |= masked & (t << 1);
    t |= masked & (t << 1);
    t |= masked & (t << 1);
    t |= masked & (t << 1);
    if ((t << 1) & 0xfefe_fefe_fefe_fefe & p) != 0 {
        fl |= t;
    }

    // -1 (West)
    t = masked & (m >> 1);
    t |= masked & (t >> 1);
    t |= masked & (t >> 1);
    t |= masked & (t >> 1);
    t |= masked & (t >> 1);
    t |= masked & (t >> 1);
    if ((t >> 1) & 0x7f7f_7f7f_7f7f_7f7f & p) != 0 {
        fl |= t;
    }

    // +8 (South)
    t = o & (m << 8);
    t |= o & (t << 8);
    t |= o & (t << 8);
    t |= o & (t << 8);
    t |= o & (t << 8);
    t |= o & (t << 8);
    if ((t << 8) & p) != 0 {
        fl |= t;
    }

    // -8 (North)
    t = o & (m >> 8);
    t |= o & (t >> 8);
    t |= o & (t >> 8);
    t |= o & (t >> 8);
    t |= o & (t >> 8);
    t |= o & (t >> 8);
    if ((t >> 8) & p) != 0 {
        fl |= t;
    }

    // +9 (SE)
    t = masked & (m << 9);
    t |= masked & (t << 9);
    t |= masked & (t << 9);
    t |= masked & (t << 9);
    t |= masked & (t << 9);
    t |= masked & (t << 9);
    if ((t << 9) & 0xfefe_fefe_fefe_fefe & p) != 0 {
        fl |= t;
    }

    // -9 (NW)
    t = masked & (m >> 9);
    t |= masked & (t >> 9);
    t |= masked & (t >> 9);
    t |= masked & (t >> 9);
    t |= masked & (t >> 9);
    t |= masked & (t >> 9);
    if ((t >> 9) & 0x7f7f_7f7f_7f7f_7f7f & p) != 0 {
        fl |= t;
    }

    // +7 (SW)
    t = masked & (m << 7);
    t |= masked & (t << 7);
    t |= masked & (t << 7);
    t |= masked & (t << 7);
    t |= masked & (t << 7);
    t |= masked & (t << 7);
    if ((t << 7) & 0x7f7f_7f7f_7f7f_7f7f & p) != 0 {
        fl |= t;
    }

    // -7 (NE)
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

pub fn parse_coord(s: &str) -> Option<u8> {
    let s = s.trim();
    if s.eq_ignore_ascii_case("pass") || s.eq_ignore_ascii_case("pa") {
        return Some(PASS_MOVE);
    }
    let b = s.as_bytes();
    if b.len() != 2 {
        return None;
    }
    let c = b[0].to_ascii_lowercase();
    let r = b[1];
    if !(b'a'..=b'h').contains(&c) || !(b'1'..=b'8').contains(&r) {
        return None;
    }
    Some((r - b'1') * 8 + (c - b'a'))
}

pub fn format_coord(sq: u8) -> String {
    if sq == PASS_MOVE {
        return "pass".to_string();
    }
    let r = sq / 8;
    let c = sq % 8;
    format!("{}{}", (b'a' + c) as char, (b'1' + r) as char)
}

// ---------------------------------------------------------------------------
// Evaluator Trait + Native HIP GPU LineTableNet Evaluator
// ---------------------------------------------------------------------------

pub trait Evaluator {
    fn eval_batch(&mut self, boards: &[Board]) -> Vec<f32>;
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum EvalBackend {
    V1,
    V2,
    V3,
    V4,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum DetectedModel {
    V1 {
        c_emb: i32,
        channels: i32,
        blocks: i32,
        use_corners: bool,
    },
    V2 {
        c_emb: i32,
        channels: i32,
        blocks: i32,
        heads: i32,
        step: u64,
    },
    V3 {
        c_emb: i32,
        channels: i32,
        blocks: i32,
        heads: i32,
        step: u64,
    },
    V4 {
        c_emb: i32,
        channels: i32,
        blocks: i32,
        heads: i32,
        step: u64,
    },
}

fn parse_model_header(hdr: &[u8]) -> Option<DetectedModel> {
    if hdr.len() < 32 {
        return None;
    }
    let rd_i32 = |off: usize| -> i32 {
        i32::from_le_bytes(hdr[off..off + 4].try_into().unwrap())
    };
    let rd_u32 = |off: usize| -> u32 {
        u32::from_le_bytes(hdr[off..off + 4].try_into().unwrap())
    };
    if &hdr[0..8] == b"LTV40001" {
        let c_emb = rd_i32(8);
        let channels = rd_i32(12);
        let blocks = rd_i32(16);
        let heads = rd_i32(20);
        let step = if hdr.len() >= 40 {
            u64::from_le_bytes(hdr[32..40].try_into().unwrap())
        } else {
            0
        };
        Some(DetectedModel::V4 {
            c_emb,
            channels,
            blocks,
            heads,
            step,
        })
    } else if &hdr[0..8] == b"LTV30001" {
        let c_emb = rd_i32(8);
        let channels = rd_i32(12);
        let blocks = rd_i32(16);
        let heads = rd_i32(20);
        let step = if hdr.len() >= 40 {
            u64::from_le_bytes(hdr[32..40].try_into().unwrap())
        } else {
            0
        };
        Some(DetectedModel::V3 {
            c_emb,
            channels,
            blocks,
            heads,
            step,
        })
    } else if &hdr[0..8] == b"LTV20001" {
        let c_emb = rd_i32(8);
        let channels = rd_i32(12);
        let blocks = rd_i32(16);
        let heads = rd_i32(20);
        let step = if hdr.len() >= 40 {
            u64::from_le_bytes(hdr[32..40].try_into().unwrap())
        } else {
            0
        };
        Some(DetectedModel::V2 {
            c_emb,
            channels,
            blocks,
            heads,
            step,
        })
    } else if &hdr[0..8] == b"LTN2\0\0\0\0" {
        let c_emb = rd_u32(8) as i32;
        let channels = rd_u32(12) as i32;
        let blocks = rd_u32(16) as i32;
        let use_corners = rd_u32(20) != 0;
        Some(DetectedModel::V1 {
            c_emb,
            channels,
            blocks,
            use_corners,
        })
    } else {
        None
    }
}

fn detect_model_header(path: &PathBuf) -> Option<DetectedModel> {
    let mut f = File::open(path).ok()?;
    let mut buf = [0u8; 40];
    let n = f.read(&mut buf).ok()?;
    parse_model_header(&buf[..n])
}

pub struct GpuLineTableEval {
    ctx: *mut c_void,
    backend: EvalBackend,
    max_b: usize,
    d4_avg: usize,
    pl_buf: Vec<u64>,
    op_buf: Vec<u64>,
    sym_buf: Vec<u8>,
    out_buf: Vec<f32>,
}

impl GpuLineTableEval {
    pub fn new(
        weights_path: &PathBuf,
        c_emb: i32,
        channels: i32,
        blocks: i32,
        use_corners: bool,
        use_bf16: bool,
        max_b: usize,
        d4_avg: usize,
    ) -> Self {
        assert!((1..=8).contains(&d4_avg), "d4_avg must be in 1..=8");
        let cstr = CString::new(weights_path.to_str().expect("utf8 weights path")).unwrap();
        let detected = detect_model_header(weights_path);
        let (ctx, backend, effective_d4_avg) = match detected {
            Some(DetectedModel::V4 {
                c_emb: hc_emb,
                channels: hc,
                blocks: hblk,
                heads: hheads,
                step,
            }) => {
                if d4_avg > 1 {
                    eprintln!(
                        "[eval] Note: LineTableNet v4 is exact D4-invariant; forcing d4_avg=1 (requested {})",
                        d4_avg
                    );
                }
                eprintln!(
                    "[eval] Loaded LineTableNet v4 (C_emb={}, C={}, Blocks={}, Heads={}, step={}, bf16={}) from {}",
                    hc_emb, hc, hblk, hheads, step, use_bf16, weights_path.display()
                );
                let ctx = unsafe {
                    ltv4_create(
                        max_b as i32,
                        hc_emb,
                        hc,
                        hblk,
                        hheads,
                        i32::from(use_bf16),
                        1,
                    )
                };
                assert!(!ctx.is_null(), "ltv4_create failed");
                let rc = unsafe { ltv4_load_weights(ctx, cstr.as_ptr()) };
                assert_eq!(rc, 0, "failed to load v4 weights from {}", weights_path.display());
                (ctx, EvalBackend::V4, 1usize)
            }
            Some(DetectedModel::V3 {
                c_emb: hc_emb,
                channels: hc,
                blocks: hblk,
                heads: hheads,
                step,
            }) => {
                if d4_avg > 1 {
                    eprintln!(
                        "[eval] Note: LineTableNet v3 is exact D4-invariant; forcing d4_avg=1 (requested {})",
                        d4_avg
                    );
                }
                eprintln!(
                    "[eval] Loaded LineTableNet v3 (C_emb={}, C={}, Blocks={}, Heads={}, step={}, bf16={}) from {}",
                    hc_emb, hc, hblk, hheads, step, use_bf16, weights_path.display()
                );
                let ctx = unsafe {
                    ltv3_create(
                        max_b as i32,
                        hc_emb,
                        hc,
                        hblk,
                        hheads,
                        i32::from(use_bf16),
                        1,
                    )
                };
                assert!(!ctx.is_null(), "ltv3_create failed");
                let rc = unsafe { ltv3_load_weights(ctx, cstr.as_ptr()) };
                assert_eq!(rc, 0, "failed to load v3 weights from {}", weights_path.display());
                (ctx, EvalBackend::V3, 1usize)
            }
            Some(DetectedModel::V2 {
                c_emb: hc_emb,
                channels: hc,
                blocks: hblk,
                heads: hheads,
                step,
            }) => {
                if d4_avg > 1 {
                    eprintln!(
                        "[eval] Note: LineTableNet v2 is exact D4-invariant; forcing d4_avg=1 (requested {})",
                        d4_avg
                    );
                }
                eprintln!(
                    "[eval] Loaded LineTableNet v2 (C_emb={}, C={}, Blocks={}, Heads={}, step={}, bf16={}) from {}",
                    hc_emb, hc, hblk, hheads, step, use_bf16, weights_path.display()
                );
                let ctx = unsafe {
                    ltv2_create(
                        max_b as i32,
                        hc_emb,
                        hc,
                        hblk,
                        hheads,
                        i32::from(use_bf16),
                        1,
                    )
                };
                assert!(!ctx.is_null(), "ltv2_create failed");
                let rc = unsafe { ltv2_load_weights(ctx, cstr.as_ptr()) };
                assert_eq!(rc, 0, "failed to load v2 weights from {}", weights_path.display());
                (ctx, EvalBackend::V2, 1usize)
            }
            Some(DetectedModel::V1 {
                c_emb: hc_emb,
                channels: hc,
                blocks: hblk,
                use_corners: hcorners,
            }) => {
                eprintln!(
                    "[eval] Loaded LineTableNet v1 (C_emb={}, C={}, Blocks={}, corners={}, bf16={}, d4_avg={}) from {}",
                    hc_emb, hc, hblk, hcorners, use_bf16, d4_avg, weights_path.display()
                );
                let ctx = unsafe {
                    lt_create(
                        max_b as i32,
                        hc_emb,
                        hc,
                        hblk,
                        i32::from(hcorners),
                        i32::from(use_bf16),
                        1,
                    )
                };
                assert!(!ctx.is_null(), "lt_create failed");
                let rc = unsafe { lt_load_weights(ctx, cstr.as_ptr()) };
                assert_eq!(rc, 0, "failed to load v1 weights from {}", weights_path.display());
                (ctx, EvalBackend::V1, d4_avg)
            }
            None => {
                let ctx = unsafe {
                    lt_create(
                        max_b as i32,
                        c_emb,
                        channels,
                        blocks,
                        i32::from(use_corners),
                        i32::from(use_bf16),
                        1,
                    )
                };
                assert!(!ctx.is_null(), "lt_create failed");
                let rc = unsafe { lt_load_weights(ctx, cstr.as_ptr()) };
                assert_eq!(rc, 0, "failed to load weights from {}", weights_path.display());
                (ctx, EvalBackend::V1, d4_avg)
            }
        };
        Self {
            ctx,
            backend,
            max_b,
            d4_avg: effective_d4_avg,
            pl_buf: Vec::with_capacity(max_b),
            op_buf: Vec::with_capacity(max_b),
            sym_buf: Vec::with_capacity(max_b),
            out_buf: vec![0.0f32; max_b],
        }
    }

    #[inline]
    unsafe fn eval_raw(
        &mut self,
        player: *const u64,
        opponent: *const u64,
        sym_ids: *const u8,
        b: i32,
        pred_out: *mut f32,
    ) {
        match self.backend {
            EvalBackend::V1 => unsafe {
                lt_eval_batch(self.ctx, player, opponent, sym_ids, b, pred_out);
            },
            EvalBackend::V2 => unsafe {
                ltv2_eval_batch(self.ctx, player, opponent, sym_ids, b, pred_out);
            },
            EvalBackend::V3 => unsafe {
                ltv3_eval_batch(self.ctx, player, opponent, sym_ids, b, pred_out);
            },
            EvalBackend::V4 => unsafe {
                ltv4_eval_batch(self.ctx, player, opponent, sym_ids, b, pred_out);
            },
        }
    }
}

impl Drop for GpuLineTableEval {
    fn drop(&mut self) {
        match self.backend {
            EvalBackend::V1 => unsafe { lt_destroy(self.ctx) },
            EvalBackend::V2 => unsafe { ltv2_destroy(self.ctx) },
            EvalBackend::V3 => unsafe { ltv3_destroy(self.ctx) },
            EvalBackend::V4 => unsafe { ltv4_destroy(self.ctx) },
        }
    }
}

impl Evaluator for GpuLineTableEval {
    fn eval_batch(&mut self, boards: &[Board]) -> Vec<f32> {
        let n = boards.len();
        if n == 0 {
            return Vec::new();
        }
        let mut results = vec![0.0f32; n];
        if self.d4_avg == 1 {
            let mut start = 0;
            while start < n {
                let b = (n - start).min(self.max_b);
                self.pl_buf.clear();
                self.op_buf.clear();
                for bd in &boards[start..start + b] {
                    self.pl_buf.push(bd.p);
                    self.op_buf.push(bd.o);
                }
                let pl_ptr = self.pl_buf.as_ptr();
                let op_ptr = self.op_buf.as_ptr();
                let out_ptr = self.out_buf.as_mut_ptr();
                unsafe {
                    self.eval_raw(pl_ptr, op_ptr, std::ptr::null(), b as i32, out_ptr);
                }
                results[start..start + b].copy_from_slice(&self.out_buf[..b]);
                start += b;
            }
        } else {
            // Evaluate selected D4 symmetries in a single batched GPU call!
            const SYMS: [u8; 8] = [0, 4, 2, 6, 1, 3, 5, 7];
            let k = self.d4_avg;
            let chunk_boards = (self.max_b / k).max(1);
            let mut start = 0;
            while start < n {
                let nb = (n - start).min(chunk_boards);
                self.pl_buf.clear();
                self.op_buf.clear();
                self.sym_buf.clear();
                for bd in &boards[start..start + nb] {
                    for &sym in &SYMS[..k] {
                        self.pl_buf.push(bd.p);
                        self.op_buf.push(bd.o);
                        self.sym_buf.push(sym);
                    }
                }
                let total_b = nb * k;
                let pl_ptr = self.pl_buf.as_ptr();
                let op_ptr = self.op_buf.as_ptr();
                let sym_ptr = self.sym_buf.as_ptr();
                let out_ptr = self.out_buf.as_mut_ptr();
                unsafe {
                    self.eval_raw(pl_ptr, op_ptr, sym_ptr, total_b as i32, out_ptr);
                }
                for i in 0..nb {
                    let mut s = 0.0f32;
                    for j in 0..k {
                        s += self.out_buf[i * k + j];
                    }
                    results[start + i] = s / (k as f32);
                }
                start += nb;
            }
        }
        // Clamp heuristic predictions to valid Othello range
        for v in &mut results {
            *v = v.clamp(-64.0, 64.0);
        }
        results
    }
}

/// Fast CPU heuristic evaluator for unit testing without GPU.
struct MockEval;
impl Evaluator for MockEval {
    fn eval_batch(&mut self, boards: &[Board]) -> Vec<f32> {
        const CORNERS: u64 = 0x8100_0000_0000_0081;
        boards
            .iter()
            .map(|b| {
                let my_mob = legal_moves_bb(b.p, b.o).count_ones() as f32;
                let op_mob = legal_moves_bb(b.o, b.p).count_ones() as f32;
                let my_c = (b.p & CORNERS).count_ones() as f32;
                let op_c = (b.o & CORNERS).count_ones() as f32;
                let disc = (b.p.count_ones() as f32) - (b.o.count_ones() as f32);
                ((my_mob - op_mob) * 1.5 + (my_c - op_c) * 10.0 + disc * 0.2).clamp(-63.0, 63.0)
            })
            .collect()
    }
}

// ---------------------------------------------------------------------------
// Unbounded Best-First Minimax with Safe Decision & Completion (UBFM_s)
//   Ref: Cohen-Solal (2020), "Learning to Play Two-Player Perfect-Information
//        Games without Knowledge"
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ResState {
    Unresolved,
    Win,  // Proved forced win (> 0) for side to move at this node
    Draw, // Proved forced draw (== 0) for side to move at this node
    Loss, // Proved forced loss (< 0) for side to move at this node
}

impl ResState {
    #[inline]
    fn neg(self) -> Self {
        match self {
            ResState::Unresolved => ResState::Unresolved,
            ResState::Win => ResState::Loss,
            ResState::Loss => ResState::Win,
            ResState::Draw => ResState::Draw,
        }
    }

    #[inline]
    fn from_terminal(score: f32) -> Self {
        if score > 0.0 {
            ResState::Win
        } else if score < 0.0 {
            ResState::Loss
        } else {
            ResState::Draw
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DecisionRule {
    Safe,    // UBFM_s: most frequently selected root move (respecting proved wins/draws/losses)
    Minimax, // Classic UBFM: highest minimax value
}

struct Node {
    board: Board,
    value: f32, // negamax value from `board.p`'s perspective in [-64, +64]
    res: ResState,
    expanded: bool,
    in_flight: bool,
    pending: u16,
    visits: u32,
    children: Vec<(u8, usize)>, // (move_sq or PASS_MOVE, child_node_id)
}

#[derive(Clone, Debug)]
pub struct SearchResult {
    pub best_move: u8,
    pub minimax_move: u8,
    pub value: f32,
    pub res: ResState,
    pub eval_nodes: usize,
    pub gpu_batches: usize,
    pub iterations: usize,
    pub max_depth: usize,
    pub root_visits: Vec<(u8, u32, f32, ResState)>,
}

// ---------------------------------------------------------------------------
// Fast Exact CPU Endgame Solver (Bitboard Alpha-Beta + Parity/Mobility + TT)
// ---------------------------------------------------------------------------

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

pub struct EndgameSolver {
    tt: Vec<ExactTtEntry>,
    mask: usize,
    pub nodes: usize,
}

impl EndgameSolver {
    pub fn new(tt_bits: u32) -> Self {
        let size = 1usize << tt_bits;
        Self {
            tt: vec![ExactTtEntry::default(); size],
            mask: size - 1,
            nodes: 0,
        }
    }

    pub fn clear(&mut self) {
        for e in &mut self.tt {
            e.p = 0;
            e.o = 0;
        }
        self.nodes = 0;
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

    pub fn solve_score(&mut self, board: Board) -> i32 {
        let emp = board.empties();
        self.ab(board.p, board.o, emp, -64, 64, false)
    }

    pub fn solve_root(&mut self, board: Board) -> (u8, i32) {
        let mut moves = board.legal_moves();
        if moves == 0 {
            return (PASS_MOVE, -self.solve_score(board.pass()));
        }
        if moves.count_ones() == 1 {
            let sq = moves.trailing_zeros() as u8;
            let sc = -self.solve_score(board.play(sq));
            return (sq, sc);
        }
        let emp = board.empties();
        let mut mv_list = [(0u8, 0i32); 36];
        let mut n = 0usize;
        let parity_mask = Self::quadrant_parity_mask(!(board.p | board.o));
        while moves != 0 {
            let sq = moves.trailing_zeros() as u8;
            moves &= moves - 1;
            let m = 1u64 << sq;
            let fl = flips_bb(board.p, board.o, m);
            let np = board.o ^ fl;
            let no = board.p | fl | m;
            let opp_mob = legal_moves_bb(np, no).count_ones() as i32;
            let mut key = -opp_mob * 8;
            if (m & parity_mask) != 0 {
                key += 12;
            }
            if (m & 0x8100_0000_0000_0081) != 0 {
                key += 40;
            }
            mv_list[n] = (sq, key);
            n += 1;
        }
        mv_list[..n].sort_unstable_by(|a, b| b.1.cmp(&a.1));

        let mut best_mv = mv_list[0].0;
        let mut best_sc = -65i32;
        let mut alpha = -64i32;
        for i in 0..n {
            let sq = mv_list[i].0;
            let cb = board.play(sq);
            let sc = if i == 0 {
                -self.ab(cb.p, cb.o, emp - 1, -64, -alpha, false)
            } else {
                let mut s = -self.ab(cb.p, cb.o, emp - 1, -alpha - 1, -alpha, false);
                if s > alpha {
                    s = -self.ab(cb.p, cb.o, emp - 1, -64, -alpha, false);
                }
                s
            };
            if sc > best_sc {
                best_sc = sc;
                best_mv = sq;
                if sc > alpha {
                    alpha = sc;
                }
            }
        }
        (best_mv, best_sc)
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

pub struct UbfmSearch {
    nodes: Vec<Node>,
    tt: HashMap<Board, usize>,
    pub decision: DecisionRule,
    pub reuse_tree: bool,
    pub batch_leaves: usize,
    pub expand_depth: u32,
    pub max_batches: usize,
    pub virtual_loss: f32,
    pub vl_margin: f32,
    pub leaf_exact: u32,
    pub root_exact: u32,
    exact_solver: EndgameSolver,
}

impl UbfmSearch {
    pub fn new(
        decision: DecisionRule,
        reuse_tree: bool,
        batch_leaves: usize,
        expand_depth: u32,
        max_batches: usize,
        virtual_loss: f32,
        vl_margin: f32,
        leaf_exact: u32,
        root_exact: u32,
    ) -> Self {
        Self {
            nodes: Vec::with_capacity(65536),
            tt: HashMap::with_capacity(65536),
            decision,
            reuse_tree,
            batch_leaves: batch_leaves.max(1),
            expand_depth: expand_depth.clamp(1, 2),
            max_batches,
            virtual_loss,
            vl_margin,
            leaf_exact,
            root_exact,
            exact_solver: EndgameSolver::new(21),
        }
    }

    pub fn clear(&mut self) {
        self.nodes.clear();
        self.tt.clear();
        self.exact_solver.clear();
    }

    fn get_or_create(&mut self, board: Board, value: f32, res: ResState) -> usize {
        if let Some(&id) = self.tt.get(&board) {
            return id;
        }
        let id = self.nodes.len();
        self.nodes.push(Node {
            board,
            value,
            res,
            expanded: res != ResState::Unresolved,
            in_flight: false,
            pending: 0,
            visits: 0,
            children: Vec::new(),
        });
        self.tt.insert(board, id);
        id
    }

    fn prepare_expand(
        &mut self,
        nid: usize,
        is_root: bool,
        to_eval_ids: &mut Vec<usize>,
        to_eval_boards: &mut Vec<Board>,
    ) -> bool {
        if self.nodes[nid].expanded && (!is_root || !self.nodes[nid].children.is_empty()) {
            return false;
        }
        let board = self.nodes[nid].board;
        if board.is_terminal() {
            let sc = board.terminal_score();
            self.nodes[nid].value = sc;
            self.nodes[nid].res = ResState::from_terminal(sc);
            self.nodes[nid].expanded = true;
            return false;
        }
        if !is_root && self.leaf_exact > 0 && board.empties() <= self.leaf_exact {
            let sc = self.exact_solver.solve_score(board) as f32;
            self.nodes[nid].value = sc;
            self.nodes[nid].res = ResState::from_terminal(sc);
            self.nodes[nid].expanded = true;
            return false;
        }

        let mut moves = board.legal_moves();
        let mut child_specs: Vec<(u8, Board)> = Vec::with_capacity(16);
        if moves == 0 {
            child_specs.push((PASS_MOVE, board.pass()));
        } else {
            while moves != 0 {
                let sq = moves.trailing_zeros() as u8;
                moves &= moves - 1;
                child_specs.push((sq, board.play(sq)));
            }
        }

        let mut children_links: Vec<(u8, usize)> = Vec::with_capacity(child_specs.len());
        for (mv, cb) in child_specs {
            if let Some(&cid) = self.tt.get(&cb) {
                children_links.push((mv, cid));
            } else if cb.is_terminal() {
                let sc = cb.terminal_score();
                let cid = self.get_or_create(cb, sc, ResState::from_terminal(sc));
                children_links.push((mv, cid));
            } else if self.leaf_exact > 0 && cb.empties() <= self.leaf_exact {
                let sc = self.exact_solver.solve_score(cb) as f32;
                let cid = self.get_or_create(cb, sc, ResState::from_terminal(sc));
                children_links.push((mv, cid));
            } else {
                let cid = self.get_or_create(cb, 0.0, ResState::Unresolved);
                children_links.push((mv, cid));
                to_eval_ids.push(cid);
                to_eval_boards.push(cb);
            }
        }

        self.nodes[nid].children = children_links;
        self.nodes[nid].expanded = true;
        true
    }

    fn expand_single<E: Evaluator>(&mut self, nid: usize, is_root: bool, eval: &mut E) -> (usize, usize) {
        if self.expand_depth == 2 {
            return self.expand_two_ply(nid, is_root, eval);
        }
        let mut ids = Vec::with_capacity(16);
        let mut boards = Vec::with_capacity(16);
        let did = self.prepare_expand(nid, is_root, &mut ids, &mut boards);
        let n_eval = boards.len();
        let mut batches = 0usize;
        if n_eval > 0 {
            let vals = eval.eval_batch(&boards);
            batches = 1;
            for (cid, v) in ids.into_iter().zip(vals.into_iter()) {
                self.nodes[cid].value = v;
            }
        }
        if did {
            self.recompute_node(nid);
        }
        (n_eval, batches)
    }

    /// 2-ply vertical batch expansion: expands `nid` AND all its newly created unresolved children
    /// in ONE single GPU batch (~80-120 grandchildren in ~3.3ms, saturating RDNA 4 along the PV!).
    fn expand_two_ply<E: Evaluator>(&mut self, nid: usize, is_root: bool, eval: &mut E) -> (usize, usize) {
        if self.nodes[nid].expanded && (!is_root || !self.nodes[nid].children.is_empty()) {
            return (0, 0);
        }
        let board = self.nodes[nid].board;
        if board.is_terminal() {
            let sc = board.terminal_score();
            self.nodes[nid].value = sc;
            self.nodes[nid].res = ResState::from_terminal(sc);
            self.nodes[nid].expanded = true;
            return (0, 0);
        }
        if !is_root && self.leaf_exact > 0 && board.empties() <= self.leaf_exact {
            let sc = self.exact_solver.solve_score(board) as f32;
            self.nodes[nid].value = sc;
            self.nodes[nid].res = ResState::from_terminal(sc);
            self.nodes[nid].expanded = true;
            return (0, 0);
        }

        let mut moves = board.legal_moves();
        let mut child_specs: Vec<(u8, Board)> = Vec::with_capacity(16);
        if moves == 0 {
            child_specs.push((PASS_MOVE, board.pass()));
        } else {
            while moves != 0 {
                let sq = moves.trailing_zeros() as u8;
                moves &= moves - 1;
                child_specs.push((sq, board.play(sq)));
            }
        }

        let mut children_links: Vec<(u8, usize)> = Vec::with_capacity(child_specs.len());
        let mut expanded_children: Vec<usize> = Vec::with_capacity(child_specs.len());
        let mut to_eval_ids: Vec<usize> = Vec::with_capacity(160);
        let mut to_eval_boards: Vec<Board> = Vec::with_capacity(160);

        for (mv, cb) in child_specs {
            if let Some(&cid) = self.tt.get(&cb) {
                children_links.push((mv, cid));
                // If already in TT as an unexpanded unresolved leaf, expand its 2nd ply too!
                if !self.nodes[cid].expanded && self.nodes[cid].res == ResState::Unresolved {
                    if self.prepare_expand(cid, false, &mut to_eval_ids, &mut to_eval_boards) {
                        expanded_children.push(cid);
                    }
                }
            } else if cb.is_terminal() {
                let sc = cb.terminal_score();
                let cid = self.get_or_create(cb, sc, ResState::from_terminal(sc));
                children_links.push((mv, cid));
            } else if self.leaf_exact > 0 && cb.empties() <= self.leaf_exact {
                let sc = self.exact_solver.solve_score(cb) as f32;
                let cid = self.get_or_create(cb, sc, ResState::from_terminal(sc));
                children_links.push((mv, cid));
            } else {
                let cid = self.get_or_create(cb, 0.0, ResState::Unresolved);
                children_links.push((mv, cid));
                if self.prepare_expand(cid, false, &mut to_eval_ids, &mut to_eval_boards) {
                    expanded_children.push(cid);
                }
            }
        }

        self.nodes[nid].children = children_links;
        self.nodes[nid].expanded = true;

        let n_eval = to_eval_boards.len();
        let mut batches = 0usize;
        if n_eval > 0 {
            let vals = eval.eval_batch(&to_eval_boards);
            batches = 1;
            for (gid, v) in to_eval_ids.into_iter().zip(vals.into_iter()) {
                self.nodes[gid].value = v;
            }
        }
        for cid in expanded_children {
            self.recompute_node(cid);
        }
        self.recompute_node(nid);
        (n_eval, batches)
    }

    /// Recompute exact negamax disc-difference value; mark node resolved ONLY when ALL children
    /// are resolved (so an opponent's +2 win NEVER hides their +22 refutation, and our +2 win
    /// NEVER hides our +20 win!).
    fn recompute_node(&mut self, nid: usize) {
        if !self.nodes[nid].expanded || self.nodes[nid].children.is_empty() {
            return;
        }
        let mut has_unresolved = false;
        let mut max_val = f32::NEG_INFINITY;

        let n_ch = self.nodes[nid].children.len();
        for i in 0..n_ch {
            let cid = self.nodes[nid].children[i].1;
            let c_val = -self.nodes[cid].value;
            if c_val > max_val {
                max_val = c_val;
            }
            if self.nodes[cid].res == ResState::Unresolved {
                has_unresolved = true;
            }
        }

        self.nodes[nid].value = max_val;
        self.nodes[nid].res = if has_unresolved {
            ResState::Unresolved
        } else {
            ResState::from_terminal(max_val)
        };
    }

    /// Select the best unresolved, non-in-flight child with optional Virtual Loss penalty
    /// and true-value margin filter (so secondary leaves in a batch never expand hopeless trash!).
    fn select_best_unresolved_child_vl(&self, nid: usize, vl: f32, max_margin: f32) -> Option<usize> {
        let mut true_best = f32::NEG_INFINITY;
        if max_margin > 0.0 {
            for &(_, cid) in &self.nodes[nid].children {
                let ch = &self.nodes[cid];
                if ch.res == ResState::Unresolved {
                    let v = -ch.value;
                    if v > true_best {
                        true_best = v;
                    }
                }
            }
        }
        let mut best_idx = None;
        let mut best_score = f32::NEG_INFINITY;
        for (i, &(_, cid)) in self.nodes[nid].children.iter().enumerate() {
            let ch = &self.nodes[cid];
            if ch.res != ResState::Unresolved || ch.in_flight {
                continue;
            }
            let true_v = -ch.value;
            if max_margin > 0.0 && true_v < true_best - max_margin {
                continue;
            }
            let score = true_v - vl * (ch.pending as f32);
            if score > best_score {
                best_score = score;
                best_idx = Some(i);
            }
        }
        best_idx
    }

    fn select_best_unresolved_child(&self, nid: usize) -> Option<usize> {
        self.select_best_unresolved_child_vl(nid, 0.0, 0.0)
    }

    pub fn search<E: Evaluator>(
        &mut self,
        root_board: Board,
        max_nodes: usize,
        eval: &mut E,
    ) -> SearchResult {
        self.search_timed(root_board, max_nodes, 0, eval)
    }

    pub fn search_timed<E: Evaluator>(
        &mut self,
        root_board: Board,
        max_nodes: usize,
        max_ms: u64,
        eval: &mut E,
    ) -> SearchResult {
        let t_search = Instant::now();
        if !self.reuse_tree {
            self.clear();
        }

        let moves = root_board.legal_moves();
        if moves == 0 {
            return SearchResult {
                best_move: PASS_MOVE,
                minimax_move: PASS_MOVE,
                value: 0.0,
                res: ResState::Unresolved,
                eval_nodes: 0,
                gpu_batches: 0,
                iterations: 0,
                max_depth: 0,
                root_visits: vec![],
            };
        }
        if moves.count_ones() == 1 {
            let sq = moves.trailing_zeros() as u8;
            return SearchResult {
                best_move: sq,
                minimax_move: sq,
                value: 0.0,
                res: ResState::Unresolved,
                eval_nodes: 0,
                gpu_batches: 0,
                iterations: 0,
                max_depth: 1,
                root_visits: vec![(sq, 1, 0.0, ResState::Unresolved)],
            };
        }

        if self.root_exact > 0 && root_board.empties() <= self.root_exact {
            let (mv, sc) = self.exact_solver.solve_root(root_board);
            let sc_f = sc as f32;
            let res = ResState::from_terminal(sc_f);
            return SearchResult {
                best_move: mv,
                minimax_move: mv,
                value: sc_f,
                res,
                eval_nodes: 0,
                gpu_batches: 0,
                iterations: 1,
                max_depth: root_board.empties() as usize,
                root_visits: vec![(mv, 1, sc_f, res)],
            };
        }

        let root_id = if let Some(&id) = self.tt.get(&root_board) {
            id
        } else {
            self.get_or_create(root_board, 0.0, ResState::Unresolved)
        };

        let mut eval_nodes = 0usize;
        let mut gpu_batches = 0usize;
        if !self.nodes[root_id].expanded || self.nodes[root_id].children.is_empty() {
            let (ev, bt) = self.expand_single(root_id, true, eval);
            eval_nodes += ev;
            gpu_batches += bt;
        }
        self.recompute_node(root_id);

        let n_root_ch = self.nodes[root_id].children.len();
        let mut root_sel_counts = vec![0u32; n_root_ch];
        let mut iterations = 0usize;
        let mut max_depth = 1usize;

        if self.batch_leaves <= 1 {
            let mut path: Vec<usize> = Vec::with_capacity(64);
            while (if max_ms > 0 {
                (t_search.elapsed().as_millis() as u64) < max_ms
            } else if self.max_batches > 0 {
                gpu_batches < self.max_batches
            } else {
                eval_nodes < max_nodes
            }) && self.nodes[root_id].res == ResState::Unresolved
            {
                let Some(root_cidx) = self.select_best_unresolved_child(root_id) else {
                    self.recompute_node(root_id);
                    break;
                };
                root_sel_counts[root_cidx] += 1;
                self.nodes[root_id].visits += 1;

                path.clear();
                path.push(root_id);
                let mut cur = self.nodes[root_id].children[root_cidx].1;
                self.nodes[cur].visits += 1;
                path.push(cur);

                while self.nodes[cur].expanded {
                    self.recompute_node(cur);
                    if self.nodes[cur].res != ResState::Unresolved {
                        break;
                    }
                    match self.select_best_unresolved_child(cur) {
                        Some(cidx) => {
                            cur = self.nodes[cur].children[cidx].1;
                            self.nodes[cur].visits += 1;
                            path.push(cur);
                        }
                        None => break,
                    }
                }

                if path.len() > max_depth {
                    max_depth = path.len();
                }

                if !self.nodes[cur].expanded && self.nodes[cur].res == ResState::Unresolved {
                    let (ev, bt) = self.expand_single(cur, false, eval);
                    eval_nodes += ev;
                    gpu_batches += bt;
                }

                for &nid in path.iter().rev() {
                    self.recompute_node(nid);
                }
                iterations += 1;
            }
        } else {
            let k_leaves = self.batch_leaves;
            let vl = self.virtual_loss;
            let margin = self.vl_margin;
            let mut batch_paths: Vec<Vec<usize>> = Vec::with_capacity(k_leaves);
            let mut batch_leaves_vec: Vec<usize> = Vec::with_capacity(k_leaves);
            let mut in_flight_marked: Vec<usize> = Vec::with_capacity(k_leaves * 4);
            let mut pending_touched: Vec<usize> = Vec::with_capacity(k_leaves * 16);
            let mut to_eval_ids: Vec<usize> = Vec::with_capacity(k_leaves * 16);
            let mut to_eval_boards: Vec<Board> = Vec::with_capacity(k_leaves * 16);

            while (if max_ms > 0 {
                (t_search.elapsed().as_millis() as u64) < max_ms
            } else if self.max_batches > 0 {
                gpu_batches < self.max_batches
            } else {
                eval_nodes < max_nodes
            }) && self.nodes[root_id].res == ResState::Unresolved
            {
                batch_paths.clear();
                batch_leaves_vec.clear();
                in_flight_marked.clear();
                pending_touched.clear();
                to_eval_ids.clear();
                to_eval_boards.clear();

                let mut progressed_any = false;
                for slot in 0..k_leaves {
                    let cur_vl = if slot == 0 { 0.0 } else { vl };
                    let cur_margin = if slot == 0 { 0.0 } else { margin };
                    let Some(root_cidx) = self.select_best_unresolved_child_vl(root_id, cur_vl, cur_margin) else {
                        break;
                    };
                    let mut path = Vec::with_capacity(32);
                    path.push(root_id);
                    let mut cur = self.nodes[root_id].children[root_cidx].1;
                    path.push(cur);

                    let mut dead_end = false;
                    while self.nodes[cur].expanded {
                        self.recompute_node(cur);
                        if self.nodes[cur].res != ResState::Unresolved {
                            for &nid in path.iter().rev() {
                                self.recompute_node(nid);
                            }
                            progressed_any = true;
                            dead_end = true;
                            break;
                        }
                        match self.select_best_unresolved_child_vl(cur, cur_vl, cur_margin) {
                            Some(cidx) => {
                                cur = self.nodes[cur].children[cidx].1;
                                path.push(cur);
                            }
                            None => {
                                self.nodes[cur].in_flight = true;
                                in_flight_marked.push(cur);
                                dead_end = true;
                                break;
                            }
                        }
                    }
                    if dead_end {
                        if self.nodes[root_id].res != ResState::Unresolved {
                            break;
                        }
                        continue;
                    }
                    if path.len() > max_depth {
                        max_depth = path.len();
                    }
                    root_sel_counts[root_cidx] += 1;
                    for &nid in &path {
                        self.nodes[nid].visits += 1;
                        if self.nodes[nid].pending == 0 {
                            pending_touched.push(nid);
                        }
                        self.nodes[nid].pending = self.nodes[nid].pending.saturating_add(1);
                    }
                    self.nodes[cur].in_flight = true;
                    in_flight_marked.push(cur);
                    batch_leaves_vec.push(cur);
                    batch_paths.push(path);
                }

                for &nid in &in_flight_marked {
                    self.nodes[nid].in_flight = false;
                }
                for &nid in &pending_touched {
                    self.nodes[nid].pending = 0;
                }

                if batch_leaves_vec.is_empty() {
                    self.recompute_node(root_id);
                    if !progressed_any {
                        break;
                    }
                    continue;
                }

                for &leaf in &batch_leaves_vec {
                    self.prepare_expand(leaf, false, &mut to_eval_ids, &mut to_eval_boards);
                }
                if !to_eval_boards.is_empty() {
                    let vals = eval.eval_batch(&to_eval_boards);
                    eval_nodes += to_eval_boards.len();
                    gpu_batches += 1;
                    for (cid, v) in to_eval_ids.iter().zip(vals.into_iter()) {
                        self.nodes[*cid].value = v;
                    }
                }
                for path in &batch_paths {
                    for &nid in path.iter().rev() {
                        self.recompute_node(nid);
                    }
                    iterations += 1;
                }
            }
        }

        let mut root_info: Vec<(u8, u32, f32, ResState)> = Vec::with_capacity(n_root_ch);
        for i in 0..n_root_ch {
            let (mv, cid) = self.nodes[root_id].children[i];
            let ch = &self.nodes[cid];
            root_info.push((mv, root_sel_counts[i], -ch.value, ch.res.neg()));
        }

        let minimax_move = select_minimax_move(&root_info);
        let safe_move = select_safe_move(&root_info, self.nodes[root_id].res);
        let best_move = match self.decision {
            DecisionRule::Safe => safe_move,
            DecisionRule::Minimax => minimax_move,
        };

        SearchResult {
            best_move,
            minimax_move,
            value: self.nodes[root_id].value,
            res: self.nodes[root_id].res,
            eval_nodes,
            gpu_batches,
            iterations,
            max_depth,
            root_visits: root_info,
        }
    }
}

// ---------------------------------------------------------------------------
// GPU-Batched Iterative-Deepening Alpha-Beta Search (depth == 1 batch eval)
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, PartialEq, Eq)]
enum AbFlag {
    Exact,
    Lower,
    Upper,
}

#[derive(Clone, Copy)]
struct AbTtEntry {
    depth: u8,
    flag: AbFlag,
    value: f32,
    best_move: u8,
}

pub struct AlphaBetaSearch {
    tt: HashMap<Board, AbTtEntry>,
    eval_cache: HashMap<Board, f32>,
    pub reuse_tree: bool,
    pub max_batches: usize, // 0 => stop by max_nodes; >0 => stop by GPU batch count
    pub leaf_exact: u32,
    pub root_exact: u32,
    exact_solver: EndgameSolver,
    eval_nodes: usize,
    gpu_batches: usize,
    max_nodes: usize,
    aborted: bool,
}

impl AlphaBetaSearch {
    pub fn new(reuse_tree: bool, max_batches: usize, leaf_exact: u32, root_exact: u32) -> Self {
        Self {
            tt: HashMap::with_capacity(65536),
            eval_cache: HashMap::with_capacity(65536),
            reuse_tree,
            max_batches,
            leaf_exact,
            root_exact,
            exact_solver: EndgameSolver::new(21),
            eval_nodes: 0,
            gpu_batches: 0,
            max_nodes: 0,
            aborted: false,
        }
    }

    pub fn clear(&mut self) {
        self.tt.clear();
        self.eval_cache.clear();
        self.exact_solver.clear();
    }

    #[inline]
    fn budget_exceeded(&self) -> bool {
        if self.max_batches > 0 {
            self.gpu_batches >= self.max_batches
        } else {
            self.eval_nodes >= self.max_nodes
        }
    }

    fn eval_depth1_batch<E: Evaluator>(&mut self, board: Board, eval: &mut E) -> (f32, u8) {
        let mut moves = board.legal_moves();
        if moves == 0 {
            let pb = board.pass();
            if pb.legal_moves() == 0 {
                return (board.terminal_score(), PASS_MOVE);
            }
            let (v, _) = self.eval_depth1_batch(pb, eval);
            return (-v, PASS_MOVE);
        }

        let mut children: [(u8, Board); 36] = [(0, Board::initial()); 36];
        let mut n = 0usize;
        while moves != 0 {
            let sq = moves.trailing_zeros() as u8;
            moves &= moves - 1;
            children[n] = (sq, board.play(sq));
            n += 1;
        }

        let mut to_eval: Vec<Board> = Vec::with_capacity(n);
        for i in 0..n {
            let cb = children[i].1;
            if self.eval_cache.contains_key(&cb) || cb.is_terminal() {
                continue;
            }
            if self.leaf_exact > 0 && cb.empties() <= self.leaf_exact {
                let sc = self.exact_solver.solve_score(cb) as f32;
                self.eval_cache.insert(cb, sc);
                continue;
            }
            to_eval.push(cb);
        }

        if !to_eval.is_empty() {
            if self.budget_exceeded() {
                self.aborted = true;
                return (0.0, children[0].0);
            }
            let vals = eval.eval_batch(&to_eval);
            self.gpu_batches += 1;
            self.eval_nodes += to_eval.len();
            for (cb, v) in to_eval.into_iter().zip(vals.into_iter()) {
                self.eval_cache.insert(cb, v);
            }
        }

        let mut best_val = f32::NEG_INFINITY;
        let mut best_mv = children[0].0;
        for i in 0..n {
            let (mv, cb) = children[i];
            let cv = if cb.is_terminal() {
                cb.terminal_score()
            } else {
                *self.eval_cache.get(&cb).unwrap()
            };
            let v = -cv;
            if v > best_val {
                best_val = v;
                best_mv = mv;
            }
        }
        (best_val, best_mv)
    }

    fn alphabeta<E: Evaluator>(
        &mut self,
        board: Board,
        depth: u8,
        mut alpha: f32,
        mut beta: f32,
        eval: &mut E,
    ) -> f32 {
        if self.aborted {
            return 0.0;
        }
        if board.is_terminal() {
            return board.terminal_score();
        }
        if self.leaf_exact > 0 && board.empties() <= self.leaf_exact {
            return self.exact_solver.solve_score(board) as f32;
        }
        if depth == 0 {
            if let Some(&v) = self.eval_cache.get(&board) {
                return v;
            }
            if self.budget_exceeded() {
                self.aborted = true;
                return 0.0;
            }
            let v = eval.eval_batch(&[board])[0];
            self.gpu_batches += 1;
            self.eval_nodes += 1;
            self.eval_cache.insert(board, v);
            return v;
        }

        let orig_alpha = alpha;
        let orig_beta = beta;
        let mut tt_mv = 64u8;
        if let Some(&entry) = self.tt.get(&board) {
            if entry.depth >= depth {
                match entry.flag {
                    AbFlag::Exact => return entry.value,
                    AbFlag::Lower => {
                        if entry.value >= beta {
                            return entry.value;
                        }
                        if entry.value > alpha {
                            alpha = entry.value;
                        }
                    }
                    AbFlag::Upper => {
                        if entry.value <= alpha {
                            return entry.value;
                        }
                        if entry.value < beta {
                            beta = entry.value;
                        }
                    }
                }
                if alpha >= beta {
                    return entry.value;
                }
            }
            tt_mv = entry.best_move;
        }

        if depth == 1 {
            let (val, best_mv) = self.eval_depth1_batch(board, eval);
            if !self.aborted {
                self.tt.insert(
                    board,
                    AbTtEntry {
                        depth: 1,
                        flag: AbFlag::Exact,
                        value: val,
                        best_move: best_mv,
                    },
                );
            }
            return val;
        }

        let mut moves = board.legal_moves();
        if moves == 0 {
            return -self.alphabeta(board.pass(), depth, -beta, -alpha, eval);
        }

        let mut mv_list: [(u8, Board, f32); 36] = [(0, Board::initial(), 0.0); 36];
        let mut n = 0usize;
        while moves != 0 {
            let sq = moves.trailing_zeros() as u8;
            moves &= moves - 1;
            let cb = board.play(sq);
            let score = if sq == tt_mv {
                10000.0
            } else if let Some(&cv) = self.eval_cache.get(&cb) {
                -cv
            } else {
                let corner = if ((1u64 << sq) & 0x8100_0000_0000_0081) != 0 { 20.0 } else { 0.0 };
                let opp_mob = cb.legal_moves().count_ones() as f32;
                corner - opp_mob * 0.5
            };
            mv_list[n] = (sq, cb, score);
            n += 1;
        }
        mv_list[..n].sort_unstable_by(|a, b| b.2.total_cmp(&a.2));

        let mut best_val = f32::NEG_INFINITY;
        let mut best_mv = mv_list[0].0;
        for i in 0..n {
            let (sq, cb, _) = mv_list[i];
            let v = -self.alphabeta(cb, depth - 1, -beta, -alpha, eval);
            if self.aborted {
                return 0.0;
            }
            if v > best_val {
                best_val = v;
                best_mv = sq;
                if v > alpha {
                    alpha = v;
                    if alpha >= beta {
                        break;
                    }
                }
            }
        }

        let flag = if best_val <= orig_alpha {
            AbFlag::Upper
        } else if best_val >= orig_beta {
            AbFlag::Lower
        } else {
            AbFlag::Exact
        };
        self.tt.insert(
            board,
            AbTtEntry {
                depth,
                flag,
                value: best_val,
                best_move: best_mv,
            },
        );
        best_val
    }

    pub fn search<E: Evaluator>(
        &mut self,
        root_board: Board,
        max_nodes: usize,
        eval: &mut E,
    ) -> SearchResult {
        self.search_timed(root_board, max_nodes, 0, eval)
    }

    pub fn search_timed<E: Evaluator>(
        &mut self,
        root_board: Board,
        max_nodes: usize,
        max_ms: u64,
        eval: &mut E,
    ) -> SearchResult {
        let t_search = Instant::now();
        if !self.reuse_tree {
            self.clear();
        }
        let moves = root_board.legal_moves();
        if moves == 0 {
            return SearchResult {
                best_move: PASS_MOVE,
                minimax_move: PASS_MOVE,
                value: 0.0,
                res: ResState::Unresolved,
                eval_nodes: 0,
                gpu_batches: 0,
                iterations: 0,
                max_depth: 0,
                root_visits: vec![],
            };
        }
        if moves.count_ones() == 1 {
            let sq = moves.trailing_zeros() as u8;
            return SearchResult {
                best_move: sq,
                minimax_move: sq,
                value: 0.0,
                res: ResState::Unresolved,
                eval_nodes: 0,
                gpu_batches: 0,
                iterations: 0,
                max_depth: 1,
                root_visits: vec![],
            };
        }
        if self.root_exact > 0 && root_board.empties() <= self.root_exact {
            let (mv, sc) = self.exact_solver.solve_root(root_board);
            let sc_f = sc as f32;
            return SearchResult {
                best_move: mv,
                minimax_move: mv,
                value: sc_f,
                res: ResState::from_terminal(sc_f),
                eval_nodes: 0,
                gpu_batches: 0,
                iterations: 1,
                max_depth: root_board.empties() as usize,
                root_visits: vec![],
            };
        }

        self.eval_nodes = 0;
        self.gpu_batches = 0;
        self.max_nodes = max_nodes;
        self.aborted = false;

        let (mut best_val, mut best_mv) = self.eval_depth1_batch(root_board, eval);
        let mut completed_depth = 1usize;
        self.tt.insert(
            root_board,
            AbTtEntry {
                depth: 1,
                flag: AbFlag::Exact,
                value: best_val,
                best_move: best_mv,
            },
        );

        let max_d = root_board.empties().min(60) as u8;
        for d in 2..=max_d {
            if self.budget_exceeded() {
                break;
            }
            let val = self.alphabeta(root_board, d, -65.0, 65.0, eval);
            if self.aborted {
                break;
            }
            if let Some(&entry) = self.tt.get(&root_board) {
                if entry.best_move < 64 && (moves & (1u64 << entry.best_move)) != 0 {
                    best_mv = entry.best_move;
                    best_val = val;
                    completed_depth = d as usize;
                }
            }
            if (d as u32) >= root_board.empties() {
                break;
            }
        }

        SearchResult {
            best_move: best_mv,
            minimax_move: best_mv,
            value: best_val,
            res: if completed_depth >= root_board.empties() as usize {
                ResState::from_terminal(best_val)
            } else {
                ResState::Unresolved
            },
            eval_nodes: self.eval_nodes,
            gpu_batches: self.gpu_batches,
            iterations: completed_depth,
            max_depth: completed_depth,
            root_visits: vec![],
        }
    }
}

pub enum SearchEngine {
    Ubfm(UbfmSearch),
    Ab(AlphaBetaSearch),
}

impl SearchEngine {
    pub fn clear(&mut self) {
        match self {
            SearchEngine::Ubfm(s) => s.clear(),
            SearchEngine::Ab(s) => s.clear(),
        }
    }

    pub fn search<E: Evaluator>(
        &mut self,
        root_board: Board,
        max_nodes: usize,
        eval: &mut E,
    ) -> SearchResult {
        match self {
            SearchEngine::Ubfm(s) => s.search(root_board, max_nodes, eval),
            SearchEngine::Ab(s) => s.search(root_board, max_nodes, eval),
        }
    }
}

/// Pure disc-difference Minimax move selection (ties broken by exact-resolved > visits).
/// Never throws away an exact -4 move for an unresolved -20 blunder!
fn select_minimax_move(root_info: &[(u8, u32, f32, ResState)]) -> u8 {
    let mut best_mv = root_info[0].0;
    let mut best_val = f32::NEG_INFINITY;
    let mut best_exact = false;
    let mut best_vis = 0u32;
    for &(mv, vis, val, res) in root_info {
        let is_exact = res != ResState::Unresolved;
        let better = val > best_val
            || (val == best_val && (is_exact && !best_exact || (is_exact == best_exact && vis > best_vis)));
        if better {
            best_val = val;
            best_exact = is_exact;
            best_vis = vis;
            best_mv = mv;
        }
    }
    best_mv
}

fn select_safe_move(root_info: &[(u8, u32, f32, ResState)], root_res: ResState) -> u8 {
    // 1. Fully resolved root -> pick exact optimal disc difference (ties by visits)
    if root_res != ResState::Unresolved {
        return select_minimax_move(root_info);
    }

    // 2. Othello disc-difference Safe Decision (UBFM_s):
    //    Never throw away a proved exact move (e.g. exact 0 draw or exact -4) when ALL unresolved
    //    moves have strictly worse backed-up scores!
    let best_exact_val = root_info
        .iter()
        .filter(|&&(_, _, _, r)| r != ResState::Unresolved)
        .map(|&(_, _, v, _)| v)
        .fold(f32::NEG_INFINITY, f32::max);
    let best_unres_val = root_info
        .iter()
        .filter(|&&(_, _, _, r)| r == ResState::Unresolved)
        .map(|&(_, _, v, _)| v)
        .fold(f32::NEG_INFINITY, f32::max);
    if best_exact_val >= best_unres_val {
        return select_minimax_move(root_info);
    }

    // 3. Pick the most frequently selected root move among moves not strictly dominated by a proved move
    //    (ties broken by highest minimax value)
    let mut best_mv = root_info[0].0;
    let mut best_vis = 0u32;
    let mut best_val = f32::NEG_INFINITY;
    let mut found = false;
    for &(mv, vis, val, _) in root_info {
        if val < best_exact_val {
            continue;
        }
        if !found || vis > best_vis || (vis == best_vis && val > best_val) {
            found = true;
            best_vis = vis;
            best_val = val;
            best_mv = mv;
        }
    }
    if found { best_mv } else { select_minimax_move(root_info) }
}

// ---------------------------------------------------------------------------
// Edax 4.4 GTP Client (No Opening Book, Exact OLIVAW Benchmark Protocol)
// ---------------------------------------------------------------------------

struct EdaxClient {
    child: Child,
    stdin: ChildStdin,
    stdout: BufReader<ChildStdout>,
    dummy_book: String,
}

impl EdaxClient {
    fn spawn(edax_bin: &PathBuf, eval_file: &PathBuf, level: u32, threads: u32) -> Self {
        let dummy_book = format!("/tmp/edax_nobook_{}.dat", std::process::id());
        let mut child = Command::new(edax_bin)
            .arg("-gtp")
            .arg("-q")
            .arg("-l")
            .arg(level.to_string())
            .arg("-n")
            .arg(threads.to_string())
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
            .unwrap_or_else(|e| panic!("failed to spawn Edax {}: {e}", edax_bin.display()));
        let stdin = child.stdin.take().unwrap();
        let stdout = BufReader::new(child.stdout.take().unwrap());
        Self { child, stdin, stdout, dummy_book }
    }

    fn spawn_deft(
        deft_bin: &PathBuf,
        model_file: &PathBuf,
        threads: u32,
        tt_mib: u32,
        game_ms: u64,
    ) -> Self {
        let mut child = Command::new(deft_bin)
            .arg("gtp")
            .arg("--model")
            .arg(model_file)
            .arg("--threads")
            .arg(threads.to_string())
            .arg("--tt-mib")
            .arg(tt_mib.to_string())
            .arg("--game-ms")
            .arg(game_ms.to_string())
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::null())
            .spawn()
            .unwrap_or_else(|e| panic!("failed to spawn deft-reversi {}: {e}", deft_bin.display()));
        let stdin = child.stdin.take().unwrap();
        let stdout = BufReader::new(child.stdout.take().unwrap());
        Self { child, stdin, stdout, dummy_book: String::new() }
    }

    fn cmd(&mut self, line: &str) -> String {
        writeln!(self.stdin, "{line}").unwrap();
        self.stdin.flush().unwrap();
        let mut resp = String::new();
        loop {
            let mut l = String::new();
            let n = self.stdout.read_line(&mut l).unwrap();
            assert!(n > 0, "Edax exited unexpectedly on command `{line}`");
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
        let mv = format_coord(sq);
        self.cmd(&format!("play {color} {mv}"));
    }

    fn time_left(&mut self, black: bool, rem_secs: f64) {
        let color = if black { "b" } else { "w" };
        self.cmd(&format!("time_left {color} {:.3} 0", rem_secs.max(0.05)));
    }

    fn genmove(&mut self, black: bool) -> u8 {
        let color = if black { "b" } else { "w" };
        let mv_str = self.cmd(&format!("genmove {color}"));
        parse_coord(&mv_str).unwrap_or_else(|| panic!("bad Edax move `{mv_str}`"))
    }
}

impl Drop for EdaxClient {
    fn drop(&mut self) {
        let _ = writeln!(self.stdin, "quit");
        let _ = self.stdin.flush();
        let _ = self.child.wait();
        if !self.dummy_book.is_empty() {
            let _ = std::fs::remove_file(&self.dummy_book);
        }
    }
}

// ---------------------------------------------------------------------------
// Self-Test (Perft + UBFM_s Correctness Verification, Zero GPU Required)
// ---------------------------------------------------------------------------

fn perft(b: Board, depth: u32) -> u64 {
    if depth == 0 {
        return 1;
    }
    let mut moves = b.legal_moves();
    if moves == 0 {
        let pb = b.pass();
        if pb.legal_moves() == 0 {
            return 1;
        }
        return perft(pb, depth - 1);
    }
    let mut sum = 0u64;
    while moves != 0 {
        let sq = moves.trailing_zeros() as u8;
        moves &= moves - 1;
        sum += perft(b.play(sq), depth - 1);
    }
    sum
}

fn run_self_test() {
    println!("1. Testing Othello bitboard Perft(1..6)...");
    let expected = [4u64, 12, 56, 244, 1396, 8200];
    let init = Board::initial();
    for (i, &exp) in expected.iter().enumerate() {
        let got = perft(init, (i + 1) as u32);
        assert_eq!(got, exp, "Perft({}) mismatch: got {got}, expected {exp}", i + 1);
        println!("   Perft({}) = {} OK", i + 1, got);
    }

    println!("2. Testing XOT opening parsing...");
    let (b_xot, btm) = Board::from_xot_seq("f5d6c4d3c2b3b4b5").unwrap();
    assert_eq!(b_xot.empties(), 52);
    assert!(btm);
    println!("   XOT f5d6c4d3c2b3b4b5 -> empties={}, black_to_move={} OK", b_xot.empties(), btm);

    println!("3. Testing UBFM_s search + completion + Safe Decision on CPU MockEval...");
    let mut eval = MockEval;
    let mut ubfm = UbfmSearch::new(DecisionRule::Safe, false, 1, 1, 0, 2.5, 4.5, 0, 0);
    let res = ubfm.search(b_xot, 400, &mut eval);
    assert!((b_xot.legal_moves() & (1u64 << res.best_move)) != 0);
    println!(
        "   UBFM_s(400): move={} (minimax={}), val={:+.2}, evals={}, batches={}, iters={}, max_depth={} OK",
        format_coord(res.best_move),
        format_coord(res.minimax_move),
        res.value,
        res.eval_nodes,
        res.gpu_batches,
        res.iterations,
        res.max_depth
    );

    // 4. Test exact endgame resolution on a near-terminal board (5 empties)
    println!("4. Testing UBFM_s exact endgame completion + EndgameSolver exactness...");
    fn brute_negamax_exact(b: Board) -> i32 {
        if b.is_terminal() {
            return b.terminal_score() as i32;
        }
        let mut moves = b.legal_moves();
        if moves == 0 {
            return -brute_negamax_exact(b.pass());
        }
        let mut best = -65i32;
        while moves != 0 {
            let sq = moves.trailing_zeros() as u8;
            moves &= moves - 1;
            let v = -brute_negamax_exact(b.play(sq));
            if v > best {
                best = v;
            }
        }
        best
    }
    fn brute_negamax_depth<E: Evaluator>(b: Board, d: u8, eval: &mut E) -> f32 {
        if b.is_terminal() {
            return b.terminal_score();
        }
        if d == 0 {
            return eval.eval_batch(&[b])[0];
        }
        let mut moves = b.legal_moves();
        if moves == 0 {
            return -brute_negamax_depth(b.pass(), d, eval);
        }
        let mut best = f32::NEG_INFINITY;
        while moves != 0 {
            let sq = moves.trailing_zeros() as u8;
            moves &= moves - 1;
            let v = -brute_negamax_depth(b.play(sq), d - 1, eval);
            if v > best {
                best = v;
            }
        }
        best
    }

    let mut solver = EndgameSolver::new(16);
    let mut rng_state = 0x1234_5678_9abc_def0u64;
    let mut tested_exact = 0usize;
    for target_emp in 1..=8u32 {
        for _ in 0..8 {
            let mut b = b_xot;
            while b.empties() > target_emp && !b.is_terminal() {
                let m = b.legal_moves();
                if m == 0 {
                    b = b.pass();
                } else {
                    rng_state = rng_state.wrapping_mul(6364136223846793005).wrapping_add(1);
                    let cnt = m.count_ones();
                    let k = (rng_state >> 33) as u32 % cnt;
                    let mut tmp = m;
                    for _ in 0..k {
                        tmp &= tmp - 1;
                    }
                    b = b.play(tmp.trailing_zeros() as u8);
                }
            }
            if b.is_terminal() || b.empties() > 8 {
                continue;
            }
            let exact_ref = brute_negamax_exact(b);
            let got = solver.solve_score(b);
            assert_eq!(got, exact_ref, "EndgameSolver mismatch at empties={}: got {got}, ref {exact_ref}", b.empties());
            if b.legal_moves() != 0 {
                let (mv, sc) = solver.solve_root(b);
                assert_eq!(sc, exact_ref, "solve_root score mismatch: {sc} vs {exact_ref}");
                assert_eq!(-brute_negamax_exact(b.play(mv)), exact_ref, "solve_root move not optimal!");
            }
            tested_exact += 1;
        }
    }
    println!("   EndgameSolver verified 100% exact on {tested_exact} random e=1..8 positions OK");

    // Speed check of EndgameSolver at e=12 and e=18 on a playout board
    let mut b12 = b_xot;
    while b12.empties() > 12 && !b12.is_terminal() {
        let m = b12.legal_moves();
        b12 = if m == 0 { b12.pass() } else { b12.play(m.trailing_zeros() as u8) };
    }
    let t0 = Instant::now();
    solver.clear();
    let sc12 = solver.solve_score(b12);
    println!(
        "   EndgameSolver(e={}) score={:+}, nodes={}, time={:.2} ms OK",
        b12.empties(),
        sc12,
        solver.nodes,
        t0.elapsed().as_secs_f64() * 1000.0
    );
    let mut b18 = b_xot;
    while b18.empties() > 18 && !b18.is_terminal() {
        let m = b18.legal_moves();
        b18 = if m == 0 { b18.pass() } else { b18.play(m.trailing_zeros() as u8) };
    }
    let mut solver21 = EndgameSolver::new(21);
    let t18 = Instant::now();
    let (mv18, sc18) = solver21.solve_root(b18);
    println!(
        "   EndgameSolver(e={}) move={}, score={:+}, nodes={}, time={:.2} ms OK",
        b18.empties(),
        format_coord(mv18),
        sc18,
        solver21.nodes,
        t18.elapsed().as_secs_f64() * 1000.0
    );

    // Test AlphaBetaSearch exactness vs brute_negamax_depth at d=1..=4
    let mut ab_test = AlphaBetaSearch::new(false, 0, 0, 0);
    for d in 1..=4u8 {
        ab_test.clear();
        ab_test.eval_nodes = 0;
        ab_test.gpu_batches = 0;
        ab_test.max_nodes = 1_000_000;
        ab_test.aborted = false;
        let got = ab_test.alphabeta(b_xot, d, -65.0, 65.0, &mut eval);
        let ref_v = brute_negamax_depth(b_xot, d, &mut eval);
        assert!(
            (got - ref_v).abs() < 1e-4,
            "AlphaBetaSearch mismatch at d={d}: got {got}, ref {ref_v}"
        );
    }
    println!("   AlphaBetaSearch(depth=1 batched) verified exact against brute Negamax at d=1..4 OK");

    // Test Multi-leaf batched UBFM + leaf_exact + 2-ply vertical expand
    let mut ubfm_bat = UbfmSearch::new(DecisionRule::Minimax, true, 4, 1, 0, 2.5, 4.5, 8, 0);
    let res_bat = ubfm_bat.search(b_xot, 400, &mut eval);
    assert!((b_xot.legal_moves() & (1u64 << res_bat.best_move)) != 0);
    println!(
        "   Batched UBFM(K=4, leaf_exact=8): move={}, evals={}, batches={} OK",
        format_coord(res_bat.best_move),
        res_bat.eval_nodes,
        res_bat.gpu_batches
    );

    let mut ubfm_2p = UbfmSearch::new(DecisionRule::Minimax, false, 1, 2, 0, 2.5, 4.5, 0, 0);
    let res_2p = ubfm_2p.search(b_xot, 1, &mut eval);
    let ref_2p = brute_negamax_depth(b_xot, 2, &mut eval);
    assert!(
        (res_2p.value - ref_2p).abs() < 1e-4,
        "2-ply expand mismatch: got {}, ref {}",
        res_2p.value,
        ref_2p
    );
    println!(
        "   2-ply vertical expand verified exact against brute depth-2 Negamax: val={:+.2}, evals={}, batches={} OK",
        res_2p.value, res_2p.eval_nodes, res_2p.gpu_batches
    );

    let mut b = b_xot;
    while b.empties() > 5 && !b.is_terminal() {
        let m = b.legal_moves();
        if m == 0 {
            b = b.pass();
        } else {
            b = b.play(m.trailing_zeros() as u8);
        }
    }
    let res_end = ubfm.search(b, 5000, &mut eval);
    assert_ne!(res_end.res, ResState::Unresolved, "5-empty board should resolve completely!");
    println!(
        "   Endgame ({} empties): move={}, res={:?}, exact_val={:+.1}, evals={} OK",
        b.empties(),
        format_coord(res_end.best_move),
        res_end.res,
        res_end.value,
        res_end.eval_nodes
    );

    // 5. Test Safe Decision draw-preservation edge case
    let info = vec![
        (10u8, 5u32, 0.0f32, ResState::Draw),
        (11u8, 50u32, -12.0f32, ResState::Unresolved),
    ];
    assert_eq!(select_safe_move(&info, ResState::Unresolved), 10u8);
    println!("   Safe Decision draw-preservation guard OK");

    // 5b. Test .ltn2 (v1) and .ltv2 (v2) model header auto-detection (pure CPU, no GPU)
    {
        let mut v1_hdr = [0u8; 40];
        v1_hdr[0..8].copy_from_slice(b"LTN2\0\0\0\0");
        v1_hdr[8..12].copy_from_slice(&32u32.to_le_bytes());
        v1_hdr[12..16].copy_from_slice(&192u32.to_le_bytes());
        v1_hdr[16..20].copy_from_slice(&6u32.to_le_bytes());
        v1_hdr[20..24].copy_from_slice(&1u32.to_le_bytes());
        assert_eq!(
            parse_model_header(&v1_hdr),
            Some(DetectedModel::V1 {
                c_emb: 32,
                channels: 192,
                blocks: 6,
                use_corners: true,
            })
        );

        let mut v2_hdr = [0u8; 40];
        v2_hdr[0..8].copy_from_slice(b"LTV20001");
        v2_hdr[8..12].copy_from_slice(&32i32.to_le_bytes());
        v2_hdr[12..16].copy_from_slice(&256i32.to_le_bytes());
        v2_hdr[16..20].copy_from_slice(&6i32.to_le_bytes());
        v2_hdr[20..24].copy_from_slice(&8i32.to_le_bytes());
        v2_hdr[32..40].copy_from_slice(&30000u64.to_le_bytes());
        assert_eq!(
            parse_model_header(&v2_hdr),
            Some(DetectedModel::V2 {
                c_emb: 32,
                channels: 256,
                blocks: 6,
                heads: 8,
                step: 30000,
            })
        );
        println!("   Model header auto-detection (v1 .ltn2 & v2 .ltv2) OK");
        let live_v2 = PathBuf::from("local/models/linetable_v2_c256_b6_all60_100k.ltv2");
        if live_v2.exists() {
            let det = detect_model_header(&live_v2);
            assert!(
                matches!(
                    det,
                    Some(DetectedModel::V2 {
                        c_emb: 32,
                        channels: 256,
                        blocks: 6,
                        heads: 8,
                        ..
                    })
                ),
                "unexpected live v2 header: {det:?}"
            );
            println!("   Verified live v2 checkpoint header on disk: {det:?} OK");
        }
    }

    // 6. Test full 1-game playout vs Edax L1 using CPU MockEval (verifies Edax GTP harness end-to-end!)
    let edax_bin = PathBuf::from("/home/azure/dev/edax-reversi/bin/lEdax-x86-64-v3");
    let edax_eval = PathBuf::from("/home/azure/dev/edax-reversi/bin/data/eval.dat");
    if edax_bin.exists() && edax_eval.exists() {
        println!("5. Testing full XOT game harness vs Edax L1 (CPU MockEval)...");
        let mut edax = EdaxClient::spawn(&edax_bin, &edax_eval, 1, 1);
        let mut eng = SearchEngine::Ubfm(UbfmSearch::new(DecisionRule::Safe, false, 1, 1, 0, 2.5, 4.5, 0, 0));
        let (diff, mv_cnt, ev_cnt, _, _) =
            play_one_game_generic("f5d6c4d3c2b3b4b5", true, 50, &mut eng, &mut eval, &mut edax);
        println!("   Full game vs Edax L1 completed cleanly: diff={diff:+}, ai_moves={mv_cnt}, evals={ev_cnt} OK");
    }

    println!("ALL SELF-TESTS PASSED!");
}

// ---------------------------------------------------------------------------
// GTP Loop
// ---------------------------------------------------------------------------

fn run_gtp(mut eval: GpuLineTableEval, nodes: usize, mut engine: SearchEngine) {
    let mut board = Board::initial();
    let mut black_to_move = true;
    let stdin = std::io::stdin();
    let mut stdout = std::io::stdout();

    for line in stdin.lock().lines() {
        let line = match line {
            Ok(l) => l,
            Err(_) => break,
        };
        let line = line.split('#').next().unwrap_or("").trim();
        if line.is_empty() {
            continue;
        }
        let parts: Vec<&str> = line.split_whitespace().collect();
        match parts[0].to_ascii_lowercase().as_str() {
            "protocol_version" => writeln!(stdout, "= 2\n").unwrap(),
            "name" => writeln!(stdout, "= LineTableNet-UBFM_s\n").unwrap(),
            "version" => writeln!(stdout, "= 0.2\n").unwrap(),
            "list_commands" => {
                writeln!(stdout, "= protocol_version\nname\nversion\nlist_commands\nboardsize\nclear_board\nplay\ngenmove\nquit\n").unwrap();
            }
            "boardsize" => writeln!(stdout, "=\n").unwrap(),
            "clear_board" => {
                board = Board::initial();
                black_to_move = true;
                engine.clear();
                writeln!(stdout, "=\n").unwrap();
            }
            "play" if parts.len() >= 3 => {
                let want_black = parts[1].eq_ignore_ascii_case("b") || parts[1].eq_ignore_ascii_case("black");
                if want_black != black_to_move {
                    board = board.pass();
                    black_to_move = !black_to_move;
                }
                if let Some(sq) = parse_coord(parts[2]) {
                    board = board.play(sq);
                    black_to_move = !black_to_move;
                    writeln!(stdout, "=\n").unwrap();
                } else {
                    writeln!(stdout, "? invalid move\n").unwrap();
                }
            }
            "genmove" if parts.len() >= 2 => {
                let want_black = parts[1].eq_ignore_ascii_case("b") || parts[1].eq_ignore_ascii_case("black");
                if want_black != black_to_move {
                    board = board.pass();
                    black_to_move = !black_to_move;
                }
                let res = engine.search(board, nodes, &mut eval);
                board = board.play(res.best_move);
                black_to_move = !black_to_move;
                writeln!(stdout, "= {}\n", format_coord(res.best_move)).unwrap();
            }
            "quit" => {
                writeln!(stdout, "=\n").unwrap();
                let _ = stdout.flush();
                break;
            }
            _ => writeln!(stdout, "? unknown command\n").unwrap(),
        }
        let _ = stdout.flush();
    }
}

// ---------------------------------------------------------------------------
// OLIVAW-Protocol XOT Match Runner vs Edax 4.4
// ---------------------------------------------------------------------------

fn play_one_game_generic<E: Evaluator>(
    opening: &str,
    ai_plays_black: bool,
    nodes: usize,
    engine: &mut SearchEngine,
    eval: &mut E,
    edax: &mut EdaxClient,
) -> (i32, usize, usize, usize, f64) {
    edax.new_game();
    engine.clear();

    let mut board = Board::initial();
    let mut black_to_move = true;
    let bytes = opening.trim().as_bytes();
    for pair in bytes.chunks_exact(2) {
        let s = std::str::from_utf8(pair).unwrap();
        let sq = parse_coord(s).unwrap();
        if board.legal_moves() == 0 {
            edax.play(black_to_move, PASS_MOVE);
            board = board.pass();
            black_to_move = !black_to_move;
        }
        edax.play(black_to_move, sq);
        board = board.play(sq);
        black_to_move = !black_to_move;
    }

    let mut ai_moves = 0usize;
    let mut total_eval_nodes = 0usize;
    let mut total_batches = 0usize;
    let mut total_ai_secs = 0.0f64;

    while !board.is_terminal() {
        let moves = board.legal_moves();
        if moves == 0 {
            edax.play(black_to_move, PASS_MOVE);
            board = board.pass();
            black_to_move = !black_to_move;
            continue;
        }
        if black_to_move == ai_plays_black {
            let t0 = Instant::now();
            let res = engine.search(board, nodes, eval);
            total_ai_secs += t0.elapsed().as_secs_f64();
            total_eval_nodes += res.eval_nodes;
            total_batches += res.gpu_batches;
            ai_moves += 1;
            let mv = res.best_move;
            assert!((moves & (1u64 << mv)) != 0, "AI played illegal move {}", format_coord(mv));
            edax.play(black_to_move, mv);
            board = board.play(mv);
        } else {
            let mv = edax.genmove(black_to_move);
            assert!((moves & (1u64 << mv)) != 0, "Edax played illegal move {}", format_coord(mv));
            board = board.play(mv);
        }
        black_to_move = !black_to_move;
    }

    let score_stm = board.terminal_score() as i32;
    let ai_diff = if black_to_move == ai_plays_black { score_stm } else { -score_stm };
    (ai_diff, ai_moves, total_eval_nodes, total_batches, total_ai_secs)
}

fn run_bench_edax(
    mut eval: GpuLineTableEval,
    edax_bin: PathBuf,
    edax_eval: PathBuf,
    openings_file: PathBuf,
    edax_level: u32,
    edax_threads: u32,
    nodes: usize,
    pairs: usize,
    offset: usize,
    mut engine: SearchEngine,
    label: String,
) {
    let f = File::open(&openings_file)
        .unwrap_or_else(|e| panic!("failed to open {}: {e}", openings_file.display()));
    let openings: Vec<String> = BufReader::new(f)
        .lines()
        .map(|l| l.unwrap().trim().to_string())
        .filter(|l| !l.is_empty())
        .collect();
    assert!(offset + pairs <= openings.len(), "not enough XOT openings");

    let mut edax = EdaxClient::spawn(&edax_bin, &edax_eval, edax_level, edax_threads);

    let mut wins = 0usize;
    let mut draws = 0usize;
    let mut losses = 0usize;
    let mut pair_wins = 0usize;
    let mut pair_draws = 0usize;
    let mut pair_losses = 0usize;
    let mut sum_diff = 0i64;
    let mut sum_moves = 0usize;
    let mut sum_evals = 0usize;
    let mut sum_batches = 0usize;
    let mut sum_secs = 0.0f64;

    println!(
        "=== LineTableNet + {} vs Edax L{} (no-book, XOT {} pairs = {} games) ===",
        label, edax_level, pairs, pairs * 2
    );
    let _ = std::io::stdout().flush();

    for p in 0..pairs {
        let op = &openings[offset + p];
        let mut pair_diffs = [0i32; 2];
        for (side_idx, &ai_black) in [true, false].iter().enumerate() {
            let (diff, mv_cnt, ev_cnt, bt_cnt, secs) =
                play_one_game_generic(op, ai_black, nodes, &mut engine, &mut eval, &mut edax);
            pair_diffs[side_idx] = diff;
            if diff > 0 {
                wins += 1;
            } else if diff == 0 {
                draws += 1;
            } else {
                losses += 1;
            }
            sum_diff += diff as i64;
            sum_moves += mv_cnt;
            sum_evals += ev_cnt;
            sum_batches += bt_cnt;
            sum_secs += secs;
        }
        let pair_sum = pair_diffs[0] + pair_diffs[1];
        if pair_sum > 0 {
            pair_wins += 1;
        } else if pair_sum == 0 {
            pair_draws += 1;
        } else {
            pair_losses += 1;
        }
        let g = (p + 1) * 2;
        let pair_pct = 100.0 * (pair_wins as f64 + 0.5 * pair_draws as f64) / ((p + 1) as f64);
        let score_pct = 100.0 * (wins as f64 + 0.5 * draws as f64) / (g as f64);
        println!(
            "  pair {:3}/{} ({}) | B:{:+3} W:{:+3} (sum:{:+3}) | pairs {}-{}-{} ({:5.1}%) | games {}-{}-{} ({:5.1}%) | avg_diff={:+.2} | {:.0} ev/{:.0} bt ({:.1} ms/mv)",
            p + 1,
            pairs,
            op,
            pair_diffs[0],
            pair_diffs[1],
            pair_sum,
            pair_wins,
            pair_draws,
            pair_losses,
            pair_pct,
            wins,
            draws,
            losses,
            score_pct,
            sum_diff as f64 / g as f64,
            sum_evals as f64 / sum_moves.max(1) as f64,
            sum_batches as f64 / sum_moves.max(1) as f64,
            1000.0 * sum_secs / sum_moves.max(1) as f64,
        );
        let _ = std::io::stdout().flush();
    }

    let g = pairs * 2;
    let pair_pct = 100.0 * (pair_wins as f64 + 0.5 * pair_draws as f64) / (pairs as f64);
    let score_pct = 100.0 * (wins as f64 + 0.5 * draws as f64) / (g as f64);
    println!(
        ">>> SUMMARY [{} vs Edax L{}]: Pair W-D-L = {}-{}-{} ({:.1}%) | Game W-D-L = {}-{}-{} ({:.1}%) | AvgDiff = {:+.2} | AvgEvals/mv = {:.1} | AvgBatches/mv = {:.1} | AvgTime/mv = {:.1} ms",
        label,
        edax_level,
        pair_wins,
        pair_draws,
        pair_losses,
        pair_pct,
        wins,
        draws,
        losses,
        score_pct,
        sum_diff as f64 / g as f64,
        sum_evals as f64 / sum_moves.max(1) as f64,
        sum_batches as f64 / sum_moves.max(1) as f64,
        1000.0 * sum_secs / sum_moves.max(1) as f64,
    );
}

// ---------------------------------------------------------------------------
// Timed Match Runner vs Deft Reversi (1-core, 60s/game, Fair GPU-Serialized Workers)
// ---------------------------------------------------------------------------

struct GpuEvalReq {
    boards: Vec<Board>,
    reply: mpsc::SyncSender<Vec<f32>>,
}

#[derive(Clone)]
struct GpuProxy {
    tx: mpsc::Sender<GpuEvalReq>,
    turn_lock: Arc<Mutex<()>>,
}

impl Evaluator for GpuProxy {
    fn eval_batch(&mut self, boards: &[Board]) -> Vec<f32> {
        let (rtx, rrx) = mpsc::sync_channel(1);
        self.tx
            .send(GpuEvalReq {
                boards: boards.to_vec(),
                reply: rtx,
            })
            .expect("GPU service thread died");
        rrx.recv().expect("GPU service reply closed")
    }
}

fn allocate_ubfm_move_ms(empties: u32, rem_ms: u64, root_exact: u32, deft_endgame: u32) -> u64 {
    if rem_ms <= 600 {
        return 30;
    }
    let eff_floor = root_exact.max(deft_endgame).min(empties);
    let endgame_reserve = if deft_endgame >= 24 {
        8000u64
    } else if deft_endgame >= 20 {
        6000u64
    } else if root_exact >= 18 {
        4500u64
    } else if root_exact >= 16 {
        2000u64
    } else {
        500u64
    };
    let safety = 500u64;
    let usable = rem_ms.saturating_sub(endgame_reserve + safety);
    if usable <= 200 {
        return (rem_ms / 12).clamp(40, 250);
    }
    let ubfm_moves_left = ((empties.saturating_sub(eff_floor) + 1) / 2).max(1) as f64;
    let weight = if empties >= 42 {
        0.85
    } else if empties >= 28 {
        1.15
    } else {
        1.35
    };
    let raw = (usable as f64 / ubfm_moves_left) * weight;
    let cap_frac = if ubfm_moves_left <= 1.5 {
        0.85
    } else if ubfm_moves_left <= 2.5 {
        0.55
    } else {
        0.30
    };
    let cap = (usable as f64 * cap_frac).max(150.0);
    raw.clamp(80.0, cap) as u64
}

fn play_one_timed_game_vs_deft(
    opening: &str,
    ai_plays_black: bool,
    game_ms: u64,
    deft_endgame: u32,
    ubfm: &mut UbfmSearch,
    gpu: &mut GpuProxy,
    deft: &mut EdaxClient,
    mut helper_deft: Option<&mut EdaxClient>,
) -> (i32, usize, usize, usize, f64, f64, String) {
    deft.new_game();
    if let Some(h) = helper_deft.as_deref_mut() {
        h.new_game();
    }
    ubfm.clear();

    let mut board = Board::initial();
    let mut black_to_move = true;
    let mut transcript = String::with_capacity(128);
    let bytes = opening.trim().as_bytes();
    for pair in bytes.chunks_exact(2) {
        let s = std::str::from_utf8(pair).unwrap();
        let sq = parse_coord(s).unwrap();
        if board.legal_moves() == 0 {
            deft.play(black_to_move, PASS_MOVE);
            if let Some(h) = helper_deft.as_deref_mut() {
                h.play(black_to_move, PASS_MOVE);
            }
            board = board.pass();
            black_to_move = !black_to_move;
        }
        deft.play(black_to_move, sq);
        if let Some(h) = helper_deft.as_deref_mut() {
            h.play(black_to_move, sq);
        }
        board = board.play(sq);
        transcript.push_str(&format_coord(sq));
        black_to_move = !black_to_move;
    }

    let mut ai_moves = 0usize;
    let mut total_eval_nodes = 0usize;
    let mut total_batches = 0usize;
    let mut ai_used_ms = 0.0f64;
    let mut deft_used_ms = 0.0f64;

    while !board.is_terminal() {
        let moves = board.legal_moves();
        if moves == 0 {
            deft.play(black_to_move, PASS_MOVE);
            if let Some(h) = helper_deft.as_deref_mut() {
                h.play(black_to_move, PASS_MOVE);
            }
            board = board.pass();
            black_to_move = !black_to_move;
            continue;
        }
        if black_to_move == ai_plays_black {
            let rem_ms = (game_ms as f64 - ai_used_ms).max(50.0) as u64;
            let mv = if deft_endgame > 0 && board.empties() <= deft_endgame {
                let h = helper_deft.as_deref_mut().expect("helper_deft required when deft_endgame > 0");
                h.time_left(black_to_move, rem_ms as f64 / 1000.0);
                let t0 = Instant::now();
                let m = h.genmove(black_to_move);
                ai_used_ms += t0.elapsed().as_secs_f64() * 1000.0;
                m
            } else {
                let move_budget_ms = allocate_ubfm_move_ms(board.empties(), rem_ms, ubfm.root_exact, deft_endgame);
                let turn_lock = Arc::clone(&gpu.turn_lock);
                let _guard = turn_lock.lock().unwrap();
                let t0 = Instant::now();
                let res = ubfm.search_timed(board, usize::MAX, move_budget_ms, gpu);
                let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
                drop(_guard);
                ai_used_ms += elapsed_ms;
                total_eval_nodes += res.eval_nodes;
                total_batches += res.gpu_batches;
                ai_moves += 1;
                if let Some(h) = helper_deft.as_deref_mut() {
                    h.play(black_to_move, res.best_move);
                }
                res.best_move
            };
            assert!((moves & (1u64 << mv)) != 0, "AI played illegal move {}", format_coord(mv));
            deft.play(black_to_move, mv);
            board = board.play(mv);
            transcript.push_str(&format_coord(mv));
        } else {
            let t0 = Instant::now();
            let mv = deft.genmove(black_to_move);
            deft_used_ms += t0.elapsed().as_secs_f64() * 1000.0;
            assert!((moves & (1u64 << mv)) != 0, "Deft played illegal move {}", format_coord(mv));
            if let Some(h) = helper_deft.as_deref_mut() {
                h.play(black_to_move, mv);
            }
            board = board.play(mv);
            transcript.push_str(&format_coord(mv));
        }
        black_to_move = !black_to_move;
    }

    let score_stm = board.terminal_score() as i32;
    let ai_diff = if black_to_move == ai_plays_black { score_stm } else { -score_stm };
    (
        ai_diff,
        ai_moves,
        total_eval_nodes,
        total_batches,
        ai_used_ms / 1000.0,
        deft_used_ms / 1000.0,
        transcript,
    )
}

#[allow(clippy::too_many_arguments)]
fn run_bench_deft(
    weights: PathBuf,
    c_emb: i32,
    channels: i32,
    blocks: i32,
    use_corners: bool,
    use_bf16: bool,
    d4_avg: usize,
    deft_bin: PathBuf,
    deft_model: PathBuf,
    deft_threads: u32,
    deft_tt_mib: u32,
    openings_file: PathBuf,
    save_games: PathBuf,
    game_ms: u64,
    pairs: usize,
    offset: usize,
    workers: usize,
    decision: DecisionRule,
    reuse_tree: bool,
    batch_leaves: usize,
    virtual_loss: f32,
    vl_margin: f32,
    leaf_exact: u32,
    root_exact: u32,
    deft_endgame: u32,
) {
    let f = File::open(&openings_file)
        .unwrap_or_else(|e| panic!("failed to open {}: {e}", openings_file.display()));
    let openings: Vec<String> = BufReader::new(f)
        .lines()
        .map(|l| l.unwrap().trim().to_string())
        .filter(|l| !l.is_empty())
        .collect();
    assert!(offset + pairs <= openings.len(), "not enough XOT openings");

    let mut games_out = File::create(&save_games)
        .unwrap_or_else(|e| panic!("failed to create {}: {e}", save_games.display()));
    writeln!(
        games_out,
        "pair\tai_color\topening\tai_diff\tgpu_s\tdeft_s\tevals\tai_moves\ttranscript"
    )
    .unwrap();
    games_out.flush().unwrap();
    let games_file = Arc::new(Mutex::new(games_out));

    // Spawn dedicated single-thread GPU service (100% HIP thread-safe!)
    let (tx, rx) = mpsc::channel::<GpuEvalReq>();
    let max_b = (64 * batch_leaves.max(1) * d4_avg).clamp(64, 512);
    let gpu_thread = std::thread::spawn(move || {
        let mut eval = GpuLineTableEval::new(
            &weights, c_emb, channels, blocks, use_corners, use_bf16, max_b, d4_avg,
        );
        while let Ok(req) = rx.recv() {
            let out = eval.eval_batch(&req.boards);
            let _ = req.reply.send(out);
        }
    });

    let proxy = GpuProxy {
        tx,
        turn_lock: Arc::new(Mutex::new(())),
    };

    let n_workers = workers.clamp(1, pairs.max(1));
    println!(
        "=== LineTableNet + UBFM({:?}, K={}, vl={:.1}/{:.1}, leaf_ex={}, root_ex={}, deft_end={}) vs Deft Reversi ({}T, {} MiB) | {}s/game, XOT {} pairs = {} games, {} workers | games -> {} ===",
        decision, batch_leaves, virtual_loss, vl_margin, leaf_exact, root_exact, deft_endgame,
        deft_threads, deft_tt_mib, game_ms / 1000, pairs, pairs * 2, n_workers, save_games.display()
    );
    let _ = std::io::stdout().flush();

    let next_pair = Arc::new(Mutex::new(0usize));
    #[derive(Default)]
    struct MatchStats {
        g_w: usize,
        g_d: usize,
        g_l: usize,
        p_w: usize,
        p_d: usize,
        p_l: usize,
        sum_diff: i64,
        sum_moves: usize,
        sum_evals: usize,
        sum_batches: usize,
        sum_ai_s: f64,
        sum_deft_s: f64,
        done_pairs: usize,
    }
    let stats = Arc::new(Mutex::new(MatchStats::default()));
    let openings_arc = Arc::new(openings);

    let mut handles = Vec::new();
    for _ in 0..n_workers {
        let next_pair = Arc::clone(&next_pair);
        let stats = Arc::clone(&stats);
        let openings_arc = Arc::clone(&openings_arc);
        let games_file = Arc::clone(&games_file);
        let mut gpu = proxy.clone();
        let deft_bin = deft_bin.clone();
        let deft_model = deft_model.clone();
        handles.push(std::thread::spawn(move || {
            let mut deft = EdaxClient::spawn_deft(&deft_bin, &deft_model, deft_threads, deft_tt_mib, game_ms);
            let mut helper_deft = if deft_endgame > 0 {
                Some(EdaxClient::spawn_deft(&deft_bin, &deft_model, deft_threads, deft_tt_mib, game_ms))
            } else {
                None
            };
            let mut ubfm = UbfmSearch::new(
                decision, reuse_tree, batch_leaves, 1, 0, virtual_loss, vl_margin, leaf_exact, root_exact,
            );
            loop {
                let p = {
                    let mut guard = next_pair.lock().unwrap();
                    if *guard >= pairs {
                        break;
                    }
                    let cur = *guard;
                    *guard += 1;
                    cur
                };
                let op = &openings_arc[offset + p];
                let mut pair_diffs = [0i32; 2];
                let mut pair_ai_s = 0.0f64;
                let mut pair_deft_s = 0.0f64;
                let mut pair_evals = 0usize;
                let mut pair_moves = 0usize;
                let mut pair_batches = 0usize;
                for (si, &ai_black) in [true, false].iter().enumerate() {
                    let (diff, mv_cnt, ev_cnt, bt_cnt, ai_s, deft_s, transcript) =
                        play_one_timed_game_vs_deft(
                            op, ai_black, game_ms, deft_endgame, &mut ubfm, &mut gpu, &mut deft, helper_deft.as_mut(),
                        );
                    {
                        let mut gf = games_file.lock().unwrap();
                        let _ = writeln!(
                            gf,
                            "{}\t{}\t{}\t{:+}\t{:.2}\t{:.2}\t{}\t{}\t{}",
                            p + 1,
                            if ai_black { "B" } else { "W" },
                            op,
                            diff,
                            ai_s,
                            deft_s,
                            ev_cnt,
                            mv_cnt,
                            transcript,
                        );
                        let _ = gf.flush();
                    }
                    pair_diffs[si] = diff;
                    pair_ai_s += ai_s;
                    pair_deft_s += deft_s;
                    pair_evals += ev_cnt;
                    pair_moves += mv_cnt;
                    pair_batches += bt_cnt;
                }
                let mut st = stats.lock().unwrap();
                for &d in &pair_diffs {
                    if d > 0 {
                        st.g_w += 1;
                    } else if d == 0 {
                        st.g_d += 1;
                    } else {
                        st.g_l += 1;
                    }
                    st.sum_diff += d as i64;
                }
                let pair_sum = pair_diffs[0] + pair_diffs[1];
                if pair_sum > 0 {
                    st.p_w += 1;
                } else if pair_sum == 0 {
                    st.p_d += 1;
                } else {
                    st.p_l += 1;
                }
                st.sum_moves += pair_moves;
                st.sum_evals += pair_evals;
                st.sum_batches += pair_batches;
                st.sum_ai_s += pair_ai_s;
                st.sum_deft_s += pair_deft_s;
                st.done_pairs += 1;
                let done_pairs = st.done_pairs;
                let g = done_pairs * 2;
                let pair_pct = 100.0 * (st.p_w as f64 + 0.5 * st.p_d as f64) / (done_pairs as f64);
                let game_pct = 100.0 * (st.g_w as f64 + 0.5 * st.g_d as f64) / (g as f64);
                println!(
                    "  pair {:2}/{} (#{:2} {}) | B:{:+3} W:{:+3} (sum:{:+3}) | pairs {}-{}-{} ({:5.1}%) | games {}-{}-{} ({:5.1}%) | avg_diff={:+.2} | {:.0} ev/mv ({:.1}s gpu vs {:.1}s deft)",
                    done_pairs,
                    pairs,
                    p + 1,
                    op,
                    pair_diffs[0],
                    pair_diffs[1],
                    pair_sum,
                    st.p_w,
                    st.p_d,
                    st.p_l,
                    pair_pct,
                    st.g_w,
                    st.g_d,
                    st.g_l,
                    game_pct,
                    st.sum_diff as f64 / g as f64,
                    st.sum_evals as f64 / st.sum_moves.max(1) as f64,
                    pair_ai_s / 2.0,
                    pair_deft_s / 2.0,
                );
                let _ = std::io::stdout().flush();
            }
        }));
    }

    for h in handles {
        h.join().unwrap();
    }
    drop(proxy);
    gpu_thread.join().unwrap();

    let st = stats.lock().unwrap();
    let g = pairs * 2;
    let pair_pct = 100.0 * (st.p_w as f64 + 0.5 * st.p_d as f64) / (pairs as f64);
    let game_pct = 100.0 * (st.g_w as f64 + 0.5 * st.g_d as f64) / (g as f64);
    println!(
        ">>> SUMMARY [LineTableNet+UBFM vs Deft Reversi ({}T, {}s)]: Pair W-D-L = {}-{}-{} ({:.1}%) | Game W-D-L = {}-{}-{} ({:.1}%) | AvgDiff = {:+.2} | AvgEvals/mv = {:.1} | AvgBatches/mv = {:.1} | AvgGameTime = {:.1}s gpu vs {:.1}s deft",
        deft_threads,
        game_ms / 1000,
        st.p_w,
        st.p_d,
        st.p_l,
        pair_pct,
        st.g_w,
        st.g_d,
        st.g_l,
        game_pct,
        st.sum_diff as f64 / g as f64,
        st.sum_evals as f64 / st.sum_moves.max(1) as f64,
        st.sum_batches as f64 / st.sum_moves.max(1) as f64,
        st.sum_ai_s / g as f64,
        st.sum_deft_s / g as f64,
    );
}

// ---------------------------------------------------------------------------
// CLI
// ---------------------------------------------------------------------------

#[derive(Parser)]
struct Cli {
    #[command(subcommand)]
    cmd: Cmd,
}

#[derive(Subcommand)]
enum Cmd {
    /// Run CPU-only unit tests (Perft 1..6, XOT, UBFM_s, EndgameSolver, Batched AB)
    SelfTest,
    /// Run as a GTP engine backed by GPU LineTableNet
    Gtp {
        #[arg(long)]
        weights: PathBuf,
        #[arg(long, default_value_t = 32)]
        c_emb: i32,
        #[arg(long, default_value_t = 192)]
        channels: i32,
        #[arg(long, default_value_t = 6)]
        blocks: i32,
        #[arg(long)]
        no_corners: bool,
        #[arg(long)]
        fp32: bool,
        #[arg(long, default_value_t = 1000)]
        nodes: usize,
        #[arg(long, default_value_t = 1)]
        d4_avg: usize,
        #[arg(long, default_value = "ubfm")]
        search: String,
        #[arg(long, default_value = "minimax")]
        decision: String,
        #[arg(long)]
        reuse_tree: bool,
        #[arg(long, default_value_t = 1)]
        batch_leaves: usize,
        #[arg(long, default_value_t = 1)]
        expand_depth: u32,
        #[arg(long, default_value_t = 0)]
        ab_batches: usize,
        #[arg(long, default_value_t = 2.5)]
        virtual_loss: f32,
        #[arg(long, default_value_t = 4.5)]
        vl_margin: f32,
        #[arg(long, default_value_t = 0)]
        leaf_exact: u32,
        #[arg(long, default_value_t = 0)]
        root_exact: u32,
    },
    /// Run paired XOT matches vs Edax 4.4 (OLIVAW benchmark protocol)
    BenchEdax {
        #[arg(long)]
        weights: PathBuf,
        #[arg(long, default_value = "/home/azure/dev/edax-reversi/bin/lEdax-x86-64-v3")]
        edax_bin: PathBuf,
        #[arg(long, default_value = "/home/azure/dev/edax-reversi/bin/data/eval.dat")]
        edax_eval: PathBuf,
        #[arg(long, default_value = "/home/azure/dev/deft-reversi/local/openings/xot/openingslarge.txt")]
        openings: PathBuf,
        #[arg(long, default_value = "bench_deft_games.tsv")]
        save_games: PathBuf,
        #[arg(long, default_value_t = 32)]
        c_emb: i32,
        #[arg(long, default_value_t = 192)]
        channels: i32,
        #[arg(long, default_value_t = 6)]
        blocks: i32,
        #[arg(long)]
        no_corners: bool,
        #[arg(long)]
        fp32: bool,
        #[arg(long, default_value_t = 10)]
        edax_level: u32,
        #[arg(long, default_value_t = 1)]
        edax_threads: u32,
        #[arg(long, default_value_t = 1000)]
        nodes: usize,
        #[arg(long, default_value_t = 20)]
        pairs: usize,
        #[arg(long, default_value_t = 0)]
        offset: usize,
        #[arg(long, default_value_t = 1)]
        d4_avg: usize,
        #[arg(long, default_value = "ubfm")]
        search: String,
        #[arg(long, default_value = "safe")]
        decision: String,
        #[arg(long)]
        reuse_tree: bool,
        #[arg(long, default_value_t = 1)]
        batch_leaves: usize,
        #[arg(long, default_value_t = 1)]
        expand_depth: u32,
        #[arg(long, default_value_t = 0)]
        ab_batches: usize,
        #[arg(long, default_value_t = 2.5)]
        virtual_loss: f32,
        #[arg(long, default_value_t = 4.5)]
        vl_margin: f32,
        #[arg(long, default_value_t = 0)]
        leaf_exact: u32,
        #[arg(long, default_value_t = 0)]
        root_exact: u32,
    },
    /// Run timed paired XOT matches vs Deft Reversi (e.g., 1 core, 60s/game)
    BenchDeft {
        #[arg(long)]
        weights: PathBuf,
        #[arg(long, default_value = "/home/azure/flipsight/deft-reversi/target/release/deft-reversi-cli")]
        deft_bin: PathBuf,
        #[arg(long, default_value = "/home/azure/flipsight/deft-eval-v24-iter2-ft-m1e2-ex28.dpr2")]
        deft_model: PathBuf,
        #[arg(long, default_value = "/home/azure/dev/deft-reversi/local/openings/xot/openingslarge.txt")]
        openings: PathBuf,
        #[arg(long, default_value = "bench_deft_games.tsv")]
        save_games: PathBuf,
        #[arg(long, default_value_t = 32)]
        c_emb: i32,
        #[arg(long, default_value_t = 192)]
        channels: i32,
        #[arg(long, default_value_t = 6)]
        blocks: i32,
        #[arg(long)]
        no_corners: bool,
        #[arg(long)]
        fp32: bool,
        #[arg(long, default_value_t = 1)]
        d4_avg: usize,
        #[arg(long, default_value_t = 1)]
        deft_threads: u32,
        #[arg(long, default_value_t = 256)]
        deft_tt_mib: u32,
        #[arg(long, default_value_t = 60000)]
        game_ms: u64,
        #[arg(long, default_value_t = 10)]
        pairs: usize,
        #[arg(long, default_value_t = 0)]
        offset: usize,
        #[arg(long, default_value_t = 2)]
        workers: usize,
        #[arg(long, default_value = "minimax")]
        decision: String,
        #[arg(long, default_value_t = true)]
        reuse_tree: bool,
        #[arg(long, default_value_t = 6)]
        batch_leaves: usize,
        #[arg(long, default_value_t = 2.5)]
        virtual_loss: f32,
        #[arg(long, default_value_t = 4.5)]
        vl_margin: f32,
        #[arg(long, default_value_t = 12)]
        leaf_exact: u32,
        #[arg(long, default_value_t = 18)]
        root_exact: u32,
        #[arg(long, default_value_t = 0)]
        deft_endgame: u32,
    },
    /// Inspect root child values & resolution states on a single move sequence
    DebugPos {
        #[arg(long)]
        weights: PathBuf,
        #[arg(long)]
        moves: String,
        #[arg(long, default_value_t = 3000)]
        ms: u64,
        #[arg(long, default_value_t = 6)]
        batch_leaves: usize,
        #[arg(long, default_value_t = 12)]
        leaf_exact: u32,
        #[arg(long)]
        fp32: bool,
    },
    /// Benchmark raw GPU eval_batch latency & throughput across batch sizes (supports .ltn2 and .ltv2)
    BenchGpu {
        #[arg(long)]
        weights: PathBuf,
        #[arg(long)]
        fp32: bool,
    },
}

fn parse_decision(s: &str) -> DecisionRule {
    match s.to_ascii_lowercase().as_str() {
        "safe" => DecisionRule::Safe,
        "minimax" => DecisionRule::Minimax,
        _ => panic!("--decision must be `safe` or `minimax`, got `{s}`"),
    }
}

fn build_engine(
    search: &str,
    decision: &str,
    reuse_tree: bool,
    batch_leaves: usize,
    expand_depth: u32,
    ab_batches: usize,
    virtual_loss: f32,
    vl_margin: f32,
    leaf_exact: u32,
    root_exact: u32,
    nodes: usize,
) -> (SearchEngine, String) {
    match search.to_ascii_lowercase().as_str() {
        "ubfm" => {
            let dec = parse_decision(decision);
            let lbl = format!(
                "UBFM({:?}, reuse={}, K={}, ed={}, bt={}, vl={:.1}/{:.1}, leaf_ex={}, root_ex={}, nodes={})",
                dec, reuse_tree, batch_leaves, expand_depth, ab_batches, virtual_loss, vl_margin, leaf_exact, root_exact, nodes
            );
            (
                SearchEngine::Ubfm(UbfmSearch::new(
                    dec,
                    reuse_tree,
                    batch_leaves,
                    expand_depth,
                    ab_batches,
                    virtual_loss,
                    vl_margin,
                    leaf_exact,
                    root_exact,
                )),
                lbl,
            )
        }
        "ab" | "alphabeta" => {
            let lbl = format!(
                "AB(reuse={}, bt={}, nodes={}, leaf_ex={}, root_ex={})",
                reuse_tree, ab_batches, nodes, leaf_exact, root_exact
            );
            (
                SearchEngine::Ab(AlphaBetaSearch::new(
                    reuse_tree, ab_batches, leaf_exact, root_exact,
                )),
                lbl,
            )
        }
        _ => panic!("--search must be `ubfm` or `ab`, got `{search}`"),
    }
}

fn main() {
    let cli = Cli::parse();
    match cli.cmd {
        Cmd::SelfTest => run_self_test(),
        Cmd::Gtp {
            weights,
            c_emb,
            channels,
            blocks,
            no_corners,
            fp32,
            nodes,
            d4_avg,
            search,
            decision,
            reuse_tree,
            batch_leaves,
            expand_depth,
            ab_batches,
            virtual_loss,
            vl_margin,
            leaf_exact,
            root_exact,
        } => {
            let max_b = (64 * batch_leaves.max(1) * (if expand_depth == 2 { 4 } else { 1 }) * d4_avg).clamp(64, 512);
            let eval = GpuLineTableEval::new(
                &weights, c_emb, channels, blocks, !no_corners, !fp32, max_b, d4_avg,
            );
            let (engine, _) = build_engine(
                &search,
                &decision,
                reuse_tree,
                batch_leaves,
                expand_depth,
                ab_batches,
                virtual_loss,
                vl_margin,
                leaf_exact,
                root_exact,
                nodes,
            );
            run_gtp(eval, nodes, engine);
        }
        Cmd::BenchEdax {
            weights,
            edax_bin,
            edax_eval,
            openings,
            c_emb,
            channels,
            blocks,
            no_corners,
            fp32,
            edax_level,
            edax_threads,
            nodes,
            pairs,
            offset,
            d4_avg,
            search,
            decision,
            reuse_tree,
            batch_leaves,
            expand_depth,
            ab_batches,
            virtual_loss,
            vl_margin,
            leaf_exact,
            root_exact,
            save_games: _,
        } => {
            let max_b = (64 * batch_leaves.max(1) * (if expand_depth == 2 { 4 } else { 1 }) * d4_avg).clamp(64, 512);
            let eval = GpuLineTableEval::new(
                &weights, c_emb, channels, blocks, !no_corners, !fp32, max_b, d4_avg,
            );
            let (engine, label) = build_engine(
                &search,
                &decision,
                reuse_tree,
                batch_leaves,
                expand_depth,
                ab_batches,
                virtual_loss,
                vl_margin,
                leaf_exact,
                root_exact,
                nodes,
            );
            run_bench_edax(
                eval,
                edax_bin,
                edax_eval,
                openings,
                edax_level,
                edax_threads,
                nodes,
                pairs,
                offset,
                engine,
                label,
            );
        }
        Cmd::BenchDeft {
            weights,
            deft_bin,
            deft_model,
            openings,
            save_games,
            c_emb,
            channels,
            blocks,
            no_corners,
            fp32,
            d4_avg,
            deft_threads,
            deft_tt_mib,
            game_ms,
            pairs,
            offset,
            workers,
            decision,
            reuse_tree,
            batch_leaves,
            virtual_loss,
            vl_margin,
            leaf_exact,
            root_exact,
            deft_endgame,
        } => {
            run_bench_deft(
                weights,
                c_emb,
                channels,
                blocks,
                !no_corners,
                !fp32,
                d4_avg,
                deft_bin,
                deft_model,
                deft_threads,
                deft_tt_mib,
                openings,
                save_games,
                game_ms,
                pairs,
                offset,
                workers,
                parse_decision(&decision),
                reuse_tree,
                batch_leaves,
                virtual_loss,
                vl_margin,
                leaf_exact,
                root_exact,
                deft_endgame,
            );
        }
        Cmd::DebugPos {
            weights,
            moves,
            ms,
            batch_leaves,
            leaf_exact,
            fp32,
        } => {
            let max_b = (64 * batch_leaves.max(1)).clamp(64, 512);
            let mut eval = GpuLineTableEval::new(&weights, 32, 192, 6, true, !fp32, max_b, 1);
            let mut board = Board::initial();
            for pair in moves.trim().as_bytes().chunks_exact(2) {
                if board.legal_moves() == 0 {
                    board = board.pass();
                }
                let sq = parse_coord(std::str::from_utf8(pair).unwrap()).unwrap();
                board = board.play(sq);
            }
            if board.legal_moves() == 0 {
                board = board.pass();
            }
            println!("Board empties = {}", board.empties());
            // 1-ply static eval of all legal moves
            let mut m = board.legal_moves();
            let mut mvs = Vec::new();
            let mut cbs = Vec::new();
            while m != 0 {
                let sq = m.trailing_zeros() as u8;
                m &= m - 1;
                mvs.push(sq);
                cbs.push(board.play(sq));
            }
            let vals = eval.eval_batch(&cbs);
            println!("--- 1-ply LineTableNet static evals ---");
            for (&sq, &v) in mvs.iter().zip(vals.iter()) {
                println!("  {} : {:+.2}", format_coord(sq), -v);
            }
            let mut ubfm = UbfmSearch::new(
                DecisionRule::Minimax, true, batch_leaves, 1, 0, 2.5, 4.5, leaf_exact, 0,
            );
            let res = ubfm.search_timed(board, usize::MAX, ms, &mut eval);
            println!(
                "--- UBFM(K={}, leaf_ex={}, {}ms) -> picked={} (val={:+.2}, res={:?}, evals={}, batches={}, depth={}) ---",
                batch_leaves, leaf_exact, ms, format_coord(res.best_move),
                res.value, res.res, res.eval_nodes, res.gpu_batches, res.max_depth
            );
            for (sq, vis, val, r) in &res.root_visits {
                println!("  {} : val={:+6.2}  res={:?}  vis={}", format_coord(*sq), val, r, vis);
            }
        }
        Cmd::BenchGpu { weights, fp32 } => {
            let mut eval = GpuLineTableEval::new(&weights, 32, 192, 6, true, !fp32, 512, 1);
            let b0 = Board::initial();
            for &bs in &[1usize, 8, 16, 32, 48, 64, 96, 128, 256, 512] {
                let boards: Vec<Board> = (0..bs).map(|_| b0).collect();
                for _ in 0..10 {
                    let _ = eval.eval_batch(&boards);
                }
                let iters = if bs <= 64 { 200 } else { 80 };
                let t0 = Instant::now();
                for _ in 0..iters {
                    let _ = eval.eval_batch(&boards);
                }
                let us = t0.elapsed().as_secs_f64() * 1e6 / (iters as f64);
                let eps = (bs as f64) * 1e6 / us;
                println!("  B={:3} | {:7.1} us/batch ({:.3} ms) | {:8.0} evals/s", bs, us, us / 1000.0, eps);
            }
        }
    }
}
