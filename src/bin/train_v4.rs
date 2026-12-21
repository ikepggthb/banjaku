use clap::Parser;
use rand::rngs::StdRng;
use rand::seq::SliceRandom;
use rand::{Rng, SeedableRng};
use std::ffi::c_void;
use std::fs::File;
use std::io::{Read, Seek, SeekFrom, Write};
use std::path::PathBuf;
use std::time::Instant;

unsafe extern "C" {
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
    fn ltv4_param_counts(
        ctx: *mut c_void,
        emb_out: *mut u64,
        dense_out: *mut u64,
        n_pairs_out: *mut i32,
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
    fn ltv4_eval_batch(
        ctx: *mut c_void,
        player: *const u64,
        opponent: *const u64,
        sym_ids: *const u8,
        b: i32,
        pred_out: *mut f32,
    );
    fn ltv4_check_d4_symmetry(
        ctx: *mut c_void,
        player: *const u64,
        opponent: *const u64,
        b: i32,
    ) -> f64;
    fn ltv4_grad_check(
        ctx: *mut c_void,
        player: *const u64,
        opponent: *const u64,
        target: *const f32,
        b: i32,
    ) -> i32;
    fn ltv4_bench_infer(
        ctx: *mut c_void,
        player: *const u64,
        opponent: *const u64,
        b: i32,
        iters: i32,
        out_us_per_batch: *mut f64,
    );
    fn ltv4_bench_train(
        ctx: *mut c_void,
        player: *const u64,
        opponent: *const u64,
        target: *const f32,
        b: i32,
        iters: i32,
        out_ms_per_step: *mut f64,
    );
    fn ltv4_save_weights(ctx: *mut c_void, path: *const std::ffi::c_char) -> i32;
    fn ltv4_load_weights(ctx: *mut c_void, path: *const std::ffi::c_char) -> i32;
}

#[derive(Parser)]
struct Args {
    #[arg(long, default_value = "/home/azure/dev/deft-reversi/local/datasets/2026-12-13_selfplay-v24-iter2-w03")]
    data: PathBuf,
    /// Phase range inclusive, e.g. 0-59 or 20-29
    #[arg(long, default_value = "0-59")]
    phases: String,
    #[arg(long, default_value_t = 32)]
    c_emb: i32,
    #[arg(long, default_value_t = 256)]
    channels: i32,
    #[arg(long, default_value_t = 10)]
    blocks: i32,
    #[arg(long, default_value_t = 8)]
    heads: i32,
    #[arg(long)]
    fp32: bool,
    #[arg(long, default_value_t = 1024)]
    batch_size: usize,
    #[arg(long, default_value_t = 200000)]
    steps: usize,
    #[arg(long, default_value_t = 10000)]
    eval_every: usize,
    #[arg(long, default_value_t = 3e-3)]
    lr_emb: f32,
    #[arg(long, default_value_t = 1.5e-3)]
    lr_dense: f32,
    #[arg(long, default_value_t = 2.0)]
    huber_delta: f32,
    #[arg(long)]
    grad_check: bool,
    #[arg(long)]
    bench_only: bool,
    #[arg(long)]
    load: Option<PathBuf>,
    #[arg(long)]
    save: Option<PathBuf>,
    /// Max test positions per phase during intermediate evals (0 = full; final eval is always full)
    #[arg(long, default_value_t = 10000)]
    eval_cap: usize,
    #[arg(long, default_value_t = 20261220)]
    seed: u64,
}

struct PhaseData {
    phase: usize,
    player: Vec<u64>,
    opponent: Vec<u64>,
    value: Vec<i16>,
}

fn load_rd_phase(data_dir: &PathBuf, phase: usize, split: &str, allow_empty: bool) -> PhaseData {
    let path = data_dir.join(format!("phase_{phase:02}")).join(format!("{split}.rd"));
    let mut f = File::open(&path).unwrap_or_else(|e| panic!("failed to open {}: {e}", path.display()));
    let mut raw = Vec::new();
    f.read_to_end(&mut raw).unwrap();
    assert!(raw.len() >= 10 && &raw[0..10] == b"RDGBBVAL1\n", "bad .rd header in {}", path.display());
    let body = &raw[10..];
    assert_eq!(body.len() % 18, 0);
    let n = body.len() / 18;
    let mut player = Vec::with_capacity(n);
    let mut opponent = Vec::with_capacity(n);
    let mut value = Vec::with_capacity(n);
    let expected_stones = (phase + 4) as u32;
    for chunk in body.chunks_exact(18) {
        let p = u64::from_le_bytes(chunk[0..8].try_into().unwrap());
        let o = u64::from_le_bytes(chunk[8..16].try_into().unwrap());
        let v = i16::from_le_bytes(chunk[16..18].try_into().unwrap());
        assert_eq!(p & o, 0, "overlapping bits in {}", path.display());
        assert_eq!((p | o).count_ones(), expected_stones, "stone count mismatch in {}", path.display());
        assert!((-64..=64).contains(&v), "out-of-range label {v} in {}", path.display());
        player.push(p);
        opponent.push(o);
        value.push(v);
    }
    if !allow_empty {
        assert!(!player.is_empty(), "empty split {} for phase {}", split, phase);
    }
    PhaseData { phase, player, opponent, value }
}

struct PhaseStream {
    phase: usize,
    file: File,
    total_records: usize,
    buf: Vec<(u64, u64, i16)>,
    pos: usize,
    raw_buf: Vec<u8>,
}

const STREAM_CHUNK: usize = 4096;

impl PhaseStream {
    fn open(data_dir: &PathBuf, phase: usize) -> Self {
        let path = data_dir.join(format!("phase_{phase:02}")).join("train.rd");
        let mut file = File::open(&path).unwrap_or_else(|e| panic!("failed to open {}: {e}", path.display()));
        let mut hdr = [0u8; 10];
        file.read_exact(&mut hdr).unwrap();
        assert_eq!(&hdr, b"RDGBBVAL1\n", "bad .rd header in {}", path.display());
        let file_len = file.metadata().unwrap().len() as usize;
        let body_len = file_len - 10;
        assert_eq!(body_len % 18, 0, "corrupt record size in {}", path.display());
        let total_records = body_len / 18;
        assert!(total_records > 0, "empty train.rd for phase {phase}");
        Self {
            phase,
            file,
            total_records,
            buf: Vec::with_capacity(STREAM_CHUNK),
            pos: 0,
            raw_buf: vec![0u8; STREAM_CHUNK * 18],
        }
    }

    fn refill(&mut self, rng: &mut StdRng) {
        let count = self.total_records.min(STREAM_CHUNK);
        let max_start = self.total_records - count;
        let start = if max_start == 0 { 0 } else { rng.gen_range(0..=max_start) };
        self.file.seek(SeekFrom::Start(10 + (start as u64) * 18)).unwrap();
        let byte_len = count * 18;
        self.file.read_exact(&mut self.raw_buf[..byte_len]).unwrap();
        self.buf.clear();
        let expected_stones = (self.phase + 4) as u32;
        for chunk in self.raw_buf[..byte_len].chunks_exact(18) {
            let p = u64::from_le_bytes(chunk[0..8].try_into().unwrap());
            let o = u64::from_le_bytes(chunk[8..16].try_into().unwrap());
            let v = i16::from_le_bytes(chunk[16..18].try_into().unwrap());
            assert_eq!(p & o, 0, "overlapping bits in phase {} train.rd", self.phase);
            assert_eq!((p | o).count_ones(), expected_stones, "stone mismatch in phase {} train.rd", self.phase);
            assert!((-64..=64).contains(&v), "out-of-range label {v} in phase {} train.rd", self.phase);
            self.buf.push((p, o, v));
        }
        self.buf.shuffle(rng);
        self.pos = 0;
    }

    #[inline]
    fn next_sample(&mut self, rng: &mut StdRng) -> (u64, u64, i16) {
        if self.pos >= self.buf.len() {
            self.refill(rng);
        }
        let rec = self.buf[self.pos];
        self.pos += 1;
        rec
    }
}

fn m3_ref_mae(stones: usize) -> f64 {
    match stones {
        14 => 2.264, 15 => 2.018, 16 => 2.006, 17 => 2.027, 18 => 2.078,
        19 => 2.112, 20 => 2.165, 21 => 2.201, 22 => 2.290, 23 => 2.411,
        24 => 3.034, 25 => 2.989, 26 => 2.959, 27 => 2.974, 28 => 3.010,
        29 => 3.049, 30 => 3.072, 31 => 3.103, 32 => 3.184, 33 => 3.282,
        34 => 3.518, 35 => 3.467, 36 => 3.420, 37 => 3.413, 38 => 3.428,
        39 => 3.427, 40 => 3.456, 41 => 3.457, 42 => 3.496, 43 => 3.528,
        _ => 0.0,
    }
}

fn evaluate(
    ctx: *mut c_void,
    test_phases: &[PhaseData],
    batch_size: usize,
    max_per_phase: usize,
    print_per_phase: bool,
) -> (f64, f64, f64) {
    let mut preds = vec![0.0f32; batch_size];
    let mut tot_abs = 0.0f64;
    let mut tot_sq = 0.0f64;
    let mut tot_n = 0usize;
    let mut mid_abs = 0.0f64;
    let mut mid_n = 0usize;
    let mut bkt_abs = [0.0f64; 6];
    let mut bkt_sq = [0.0f64; 6];
    let mut bkt_n = [0usize; 6];

    if print_per_phase {
        println!("\n=== Per-stone test MAE vs Current M3 (Iter 2 test.rd) ===");
    }
    for ph in test_phases {
        let n = if max_per_phase > 0 { ph.player.len().min(max_per_phase) } else { ph.player.len() };
        if n == 0 {
            continue;
        }
        let mut p_abs = 0.0f64;
        let mut p_sq = 0.0f64;
        let mut start = 0;
        while start < n {
            let b = (n - start).min(batch_size);
            unsafe {
                ltv4_eval_batch(
                    ctx,
                    ph.player[start..].as_ptr(),
                    ph.opponent[start..].as_ptr(),
                    std::ptr::null(),
                    b as i32,
                    preds.as_mut_ptr(),
                );
            }
            for i in 0..b {
                let d = preds[i] as f64 - ph.value[start + i] as f64;
                p_abs += d.abs();
                p_sq += d * d;
            }
            start += b;
        }
        let stones = ph.phase + 4;
        if print_per_phase {
            let mae = p_abs / n as f64;
            let rmse = (p_sq / n as f64).sqrt();
            let ref_m = m3_ref_mae(stones);
            if ref_m > 0.0 {
                println!(
                    "  stones={stones:2} (e={:2}) | LineTableNet-v4={mae:.3} (RMSE {rmse:.3}) | M3={ref_m:.3} | delta={:+.3}",
                    64 - stones,
                    mae - ref_m
                );
            } else {
                println!(
                    "  stones={stones:2} (e={:2}) | LineTableNet-v4={mae:.3} (RMSE {rmse:.3})",
                    64 - stones
                );
            }
        }
        let bkt = (ph.phase / 10).min(5);
        bkt_abs[bkt] += p_abs;
        bkt_sq[bkt] += p_sq;
        bkt_n[bkt] += n;
        if (20..=29).contains(&ph.phase) {
            mid_abs += p_abs;
            mid_n += n;
        }
        tot_abs += p_abs;
        tot_sq += p_sq;
        tot_n += n;
    }
    if print_per_phase && test_phases.len() > 10 {
        println!("\n=== 10-Phase Bucket Summary (Iter 2 test.rd) ===");
        for bkt in 0..6 {
            if bkt_n[bkt] > 0 {
                let lo_e = 60 - (bkt * 10 + 9);
                let hi_e = 60 - (bkt * 10);
                println!(
                    "  bucket {bkt} (e={lo_e:2}..={hi_e:2}, n={:7}) | MAE={:.4} | RMSE={:.4}",
                    bkt_n[bkt],
                    bkt_abs[bkt] / bkt_n[bkt] as f64,
                    (bkt_sq[bkt] / bkt_n[bkt] as f64).sqrt(),
                );
            }
        }
    }
    let mid_mae = if mid_n > 0 { mid_abs / mid_n as f64 } else { 0.0 };
    (tot_abs / tot_n as f64, (tot_sq / tot_n as f64).sqrt(), mid_mae)
}

fn main() {
    let args = Args::parse();
    assert!(args.batch_size > 0, "--batch-size must be > 0");
    assert!(args.eval_every > 0, "--eval-every must be > 0");
    let (lo, hi): (usize, usize) = {
        let mut it = args.phases.split('-');
        (it.next().unwrap().parse().unwrap(), it.next().unwrap().parse().unwrap())
    };
    assert!(lo <= hi, "invalid --phases range {lo}-{hi}");
    let phases: Vec<usize> = (lo..=hi).collect();

    if args.grad_check {
        let test0 = load_rd_phase(&args.data, 25, "test", false);
        let b = 4usize;
        // Exact FP32 check covering both Spatial3 (even blocks) & 64-sq Self-Attention (odd blocks)
        let c_emb = 16;
        let c = 64;
        let n_blocks = 4;
        let n_heads = 4;
        let ctx = unsafe { ltv4_create(b as i32, c_emb, c, n_blocks, n_heads, 0, args.seed) };
        assert!(!ctx.is_null(), "ltv4_create failed");
        let (mut n_emb, mut n_dense, mut n_pairs) = (0u64, 0u64, 0i32);
        unsafe { ltv4_param_counts(ctx, &mut n_emb, &mut n_dense, &mut n_pairs) };
        println!(
            "LineTableNet v4 [grad-check]: C_emb={c_emb}, C={c}, Blocks={n_blocks} (Spatial5-v2+QK-Attn), Heads={n_heads}, D4-pairs={n_pairs}"
        );
        println!(
            "Params: d4_tables={:.2}M, dense={:.3}M, total={:.2}M",
            n_emb as f64 / 1e6, n_dense as f64 / 1e6, (n_emb + n_dense) as f64 / 1e6
        );

        let max_d4 = unsafe {
            ltv4_check_d4_symmetry(ctx, test0.player.as_ptr(), test0.opponent.as_ptr(), b as i32)
        };
        println!("\n[D4 symmetry check (FP32)] max |f(board) - f(sym(board))| over all 8 symmetries (B={b}): {max_d4:.3e}");
        if max_d4 > 1e-4 {
            eprintln!("D4 SYMMETRY CHECK FAILED: max_diff={max_d4:.3e}");
            unsafe { ltv4_destroy(ctx) };
            std::process::exit(1);
        }
        println!("D4 SYMMETRY CHECK PASSED!");

        let tgt: Vec<f32> = test0.value[..b].iter().map(|&v| v as f32).collect();
        println!("\nRunning exact FP32 finite-difference gradient check (B={b})...");
        let failed = unsafe {
            ltv4_grad_check(ctx, test0.player.as_ptr(), test0.opponent.as_ptr(), tgt.as_ptr(), b as i32)
        };
        unsafe { ltv4_destroy(ctx) };
        if failed == 0 {
            println!("ALL GRADIENT CHECKS PASSED!");
        } else {
            eprintln!("GRADIENT CHECK FAILED: {failed} parameters mismatched!");
            std::process::exit(1);
        }
        return;
    }

    if args.bench_only {
        let test0 = load_rd_phase(&args.data, 25, "test", false);
        let max_b = 1024usize;
        let ctx = unsafe {
            ltv4_create(
                max_b as i32, args.c_emb, args.channels, args.blocks, args.heads,
                i32::from(!args.fp32), args.seed,
            )
        };
        assert!(!ctx.is_null(), "ltv4_create failed");
        let (mut n_emb, mut n_dense, mut n_pairs) = (0u64, 0u64, 0i32);
        unsafe { ltv4_param_counts(ctx, &mut n_emb, &mut n_dense, &mut n_pairs) };
        println!(
            "LineTableNet v4: C_emb={}, C={}, Blocks={}, Heads={}, D4-pairs={}, bf16={}",
            args.c_emb, args.channels, args.blocks, args.heads, n_pairs, !args.fp32
        );
        println!(
            "Params: d4_tables={:.2}M, dense={:.2}M, total={:.2}M",
            n_emb as f64 / 1e6, n_dense as f64 / 1e6, (n_emb + n_dense) as f64 / 1e6
        );

        let max_d4 = unsafe {
            ltv4_check_d4_symmetry(ctx, test0.player.as_ptr(), test0.opponent.as_ptr(), 16)
        };
        println!("[D4 symmetry check] max_diff over all 8 symmetries (B=16): {max_d4:.3e}");

        let mut bench_pl = Vec::with_capacity(max_b);
        let mut bench_op = Vec::with_capacity(max_b);
        let mut bench_va = Vec::with_capacity(max_b);
        for i in 0..max_b {
            let idx = i % test0.player.len();
            bench_pl.push(test0.player[idx]);
            bench_op.push(test0.opponent[idx]);
            bench_va.push(test0.value[idx] as f32);
        }
        println!("\n=== LineTableNet v4 GPU Inference Speed (RX 9070 XT) ===");
        for &bs in &[1usize, 16, 64, 256, 1024] {
            let mut us = 0.0f64;
            let iters = if bs <= 64 { 200 } else { 80 };
            unsafe {
                ltv4_bench_infer(ctx, bench_pl.as_ptr(), bench_op.as_ptr(), bs as i32, iters, &mut us);
            }
            let ev_s = (bs as f64) / (us * 1e-6);
            println!(
                "  batch={bs:4} | {:8.1}k eval/s | {:8.1} us/batch ({:6.2} us/eval)",
                ev_s / 1e3, us, us / bs as f64
            );
        }
        let mut ms_step = 0.0f64;
        unsafe {
            ltv4_bench_train(
                ctx, bench_pl.as_ptr(), bench_op.as_ptr(), bench_va.as_ptr(),
                max_b as i32, 10, &mut ms_step,
            );
        }
        let pos_s = (max_b as f64) / (ms_step * 1e-3);
        println!(
            "\n=== LineTableNet v4 GPU Training Step Speed (B={max_b}) ===\n  {:6.2} ms/step | {:6.1}k pos/s",
            ms_step, pos_s / 1e3
        );
        unsafe { ltv4_destroy(ctx) };
        return;
    }

    let t_load = Instant::now();
    let test_phases: Vec<PhaseData> = phases.iter().map(|&ph| load_rd_phase(&args.data, ph, "test", true)).collect();
    let mut train_streams: Vec<PhaseStream> = phases.iter().map(|&ph| PhaseStream::open(&args.data, ph)).collect();
    let n_train: usize = train_streams.iter().map(|s| s.total_records).sum();
    let n_test: usize = test_phases.iter().map(|p| p.player.len()).sum();
    assert!(n_test > 0, "no test records found across phases {lo}..={hi}");
    println!(
        "Opened streaming train + loaded test for phases {lo}..={hi} in {:.2}s: train={:.2}M, test={:.2}M",
        t_load.elapsed().as_secs_f64(),
        n_train as f64 / 1e6,
        n_test as f64 / 1e6
    );

    let ctx = unsafe {
        ltv4_create(
            args.batch_size.max(1024) as i32,
            args.c_emb,
            args.channels,
            args.blocks,
            args.heads,
            i32::from(!args.fp32),
            args.seed,
        )
    };
    assert!(!ctx.is_null(), "ltv4_create failed");
    if let Some(ref load_path) = args.load {
        let cstr = std::ffi::CString::new(load_path.to_str().expect("utf8 path")).unwrap();
        let rc = unsafe { ltv4_load_weights(ctx, cstr.as_ptr()) };
        assert_eq!(rc, 0, "ltv4_load_weights failed for {}", load_path.display());
        println!("Warm-started weights from {}", load_path.display());
    }
    let (mut n_emb, mut n_dense, mut n_pairs) = (0u64, 0u64, 0i32);
    unsafe { ltv4_param_counts(ctx, &mut n_emb, &mut n_dense, &mut n_pairs) };
    println!(
        "LineTableNet v4: C_emb={}, C={}, Blocks={}, Heads={}, D4-pairs={}, bf16={}",
        args.c_emb, args.channels, args.blocks, args.heads, n_pairs, !args.fp32
    );
    println!(
        "Params: d4_tables={:.2}M, dense={:.2}M, total={:.2}M",
        n_emb as f64 / 1e6, n_dense as f64 / 1e6, (n_emb + n_dense) as f64 / 1e6
    );

    let b = args.batch_size;
    let total_steps = args.steps;
    let seed = args.seed;
    let warmup = (args.steps / 15).clamp(100, 1000);
    let lr_mult = |step: usize| -> f32 {
        if step < warmup {
            (step + 1) as f32 / warmup as f32
        } else {
            let p = (step - warmup) as f64 / (args.steps - warmup).max(1) as f64;
            (0.05 + 0.95 * 0.5 * (1.0 + (std::f64::consts::PI * p).cos())) as f32
        }
    };

    println!(
        "\nTraining for {} steps (batch={}, total={:.1}M samples, exact D4-equivariant)...",
        args.steps, b, (args.steps * b) as f64 / 1e6
    );
    let t_start = Instant::now();
    let mut t_log = Instant::now();
    let mut run_loss = 0.0f64;
    let mut run_mae = 0.0f64;
    let mut log_cnt = 0usize;
    let mut best_mae = f64::INFINITY;

    let mut cum_w = Vec::with_capacity(train_streams.len());
    let mut total_w = 0u64;
    for s in &train_streams {
        let w = if train_streams.len() > 10 {
            (s.total_records as u64).max(500_000)
        } else {
            1
        };
        total_w += w;
        cum_w.push(total_w);
    }

    struct BatchBuf {
        pl: Vec<u64>,
        op: Vec<u64>,
        va: Vec<f32>,
    }
    let (tx_full, rx_full) = std::sync::mpsc::sync_channel::<BatchBuf>(2);
    let (tx_empty, rx_empty) = std::sync::mpsc::sync_channel::<BatchBuf>(3);
    for _ in 0..3 {
        let _ = tx_empty.send(BatchBuf {
            pl: vec![0u64; b],
            op: vec![0u64; b],
            va: vec![0.0f32; b],
        });
    }
    let prefetch_handle = std::thread::spawn(move || {
        let mut rng = StdRng::seed_from_u64(seed);
        for step in 1..=total_steps {
            let Ok(mut buf) = rx_empty.recv() else { break };
            for i in 0..b {
                let ph_idx = if train_streams.len() <= 10 {
                    (i + step) % train_streams.len()
                } else {
                    let r = rng.gen_range(0..total_w);
                    cum_w.partition_point(|&cw| cw <= r)
                };
                let (p, o, v) = train_streams[ph_idx].next_sample(&mut rng);
                buf.pl[i] = p;
                buf.op[i] = o;
                buf.va[i] = v as f32;
            }
            if tx_full.send(buf).is_err() {
                break;
            }
        }
    });

    for step in 1..=args.steps {
        let buf = rx_full.recv().expect("prefetch thread ended early");
        let mult = lr_mult(step - 1);
        let (mut loss, mut mae) = (0.0f32, 0.0f32);
        unsafe {
            ltv4_train_step(
                ctx,
                buf.pl.as_ptr(),
                buf.op.as_ptr(),
                buf.va.as_ptr(),
                std::ptr::null(),
                b as i32,
                args.lr_emb * mult,
                args.lr_dense * mult,
                args.huber_delta,
                &mut loss,
                &mut mae,
            );
        }
        let _ = tx_empty.send(buf);
        run_loss += loss as f64;
        run_mae += mae as f64;
        log_cnt += 1;

        if step == 1 || step == 20 || step % 500 == 0 {
            let dt = t_log.elapsed().as_secs_f64().max(1e-6);
            let sps = (log_cnt * b) as f64 / dt;
            println!(
                "  step {:6}/{} | train_huber={:.4} train_mae={:.3} | lr={:.2e} | {:6.1}k pos/s | elapsed={:6.1}s",
                step, args.steps,
                run_loss / log_cnt as f64,
                run_mae / log_cnt as f64,
                args.lr_dense * mult,
                sps / 1e3,
                t_start.elapsed().as_secs_f64()
            );
            let _ = std::io::stdout().flush();
            run_loss = 0.0;
            run_mae = 0.0;
            log_cnt = 0;
            t_log = Instant::now();
        }

        if step % args.eval_every == 0 || step == args.steps {
            let is_final = step == args.steps;
            let (cmp_mae, cmp_rmse, cmp_mid) = evaluate(ctx, &test_phases, b, args.eval_cap, is_final && args.eval_cap == 0);
            let improved = cmp_mae < best_mae;
            if improved {
                best_mae = cmp_mae;
                if let Some(ref save_path) = args.save {
                    let cstr = std::ffi::CString::new(save_path.to_str().expect("utf8 path")).unwrap();
                    let rc = unsafe { ltv4_save_weights(ctx, cstr.as_ptr()) };
                    if rc != 0 {
                        eprintln!("Failed to save best weights to {}", save_path.display());
                        unsafe { ltv4_destroy(ctx) };
                        std::process::exit(1);
                    }
                }
            }
            if is_final && args.eval_cap > 0 {
                println!(
                    "  >>> [EVAL  step {:6}] cap{} test MAE={:.4} | e31..40={:.4} | RMSE={:.4}{}",
                    step, args.eval_cap, cmp_mae, cmp_mid, cmp_rmse,
                    if improved && args.save.is_some() { " [SAVED BEST]" } else { "" }
                );
                let (te_mae, te_rmse, mid_mae) = evaluate(ctx, &test_phases, b, 0, true);
                println!(
                    "  >>> [FINAL step {:6}] full test MAE={:.4} | e31..40={:.4} (M3 3.066 / v2 2.675 / v3 2.592) | RMSE={:.4}",
                    step, te_mae, mid_mae, te_rmse
                );
            } else {
                println!(
                    "  >>> [{} step {:6}] test MAE={:.4} | e31..40={:.4} (M3 3.066 / v2 2.675 / v3 2.592) | RMSE={:.4}{}",
                    if is_final { "FINAL" } else { "EVAL " },
                    step, cmp_mae, cmp_mid, cmp_rmse,
                    if improved && args.save.is_some() { " [SAVED BEST]" } else { "" }
                );
            }
            let _ = std::io::stdout().flush();
            t_log = Instant::now();
        }
    }

    drop(tx_empty);
    drop(rx_full);
    let _ = prefetch_handle.join();

    if let Some(ref save_path) = args.save {
        println!("Best test MAE={:.4} saved at {}", best_mae, save_path.display());
    }
    unsafe { ltv4_destroy(ctx) };
}
