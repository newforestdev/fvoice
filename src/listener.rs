use crate::runtime::*;
use rustfft::{num_complex::Complex32, FftPlanner};
use std::collections::VecDeque;
pub const FRAME: usize = 1280;
#[derive(Clone)]
pub struct Listener {
    w: Weights,
    packed: bool,
    c: Value,
    filters: A,
    fft: std::sync::Arc<dyn rustfft::Fft<f32>>,
    pcm: Vec<f32>,
    center: usize,
    seen: i32,
    buffers: HashMap<String, A>,
    ready: VecDeque<A>,
    relative_keys: Vec<A>,
    window: [f32; 400],
    power: Vec<f32>,
    scratch: Vec<Complex32>,
}
impl Listener {
    pub fn load(dir: &Path) -> Result<Self> {
        Self::load_with_precision(dir, true)
    }
    fn load_with_precision(dir: &Path, packed: bool) -> Result<Self> {
        let root = config(dir.join("amphionlive.json"))?;
        let p = dir.join("encoder");
        let c = config(p.join("config.json"))?["encoder_config"].clone();
        ensure!(
            root["att_context_size"][1] == 1
                && n(&c, "subsampling_factor") == 8
                && n(&c, "num_mel_bins") == 128,
            "unsupported frontend"
        );
        let d = n(&c, "hidden_size");
        let len = n(&c, "sliding_window") + 1;
        let mut pe = vec![];
        for j in (1 - len..len).rev() {
            for i in 0..d / 2 {
                let a = j as f64 * 10000f64.powf(-2. * i as f64 / d as f64);
                pe.extend([a.sin() as f32, a.cos() as f32]);
            }
        }
        // Position projections are identical for every two-frame query.
        // Materialize once and release their much larger source matrices.
        let pos = A::from_slice(&pe, &[1, 2 * len - 1, d]);
        let h = n(&c, "num_attention_heads");
        let mut w = Weights::load(p.join("encoder_mlx.safetensors"))?;
        let mut relative_keys = Vec::new();
        for i in 0..n(&c, "num_hidden_layers") {
            let name = format!("layers.{i}.self_attn.relative_k_proj");
            let keys = w
                .linear(&name, &pos)?
                .reshape(&[1, -1, h, d / h])?
                .transpose_axes(&[0, 2, 3, 1])?;
            relative_keys.push(keys);
            w.w.remove(&format!("{name}.weight"));
        }
        mlx_rs::transforms::eval(relative_keys.iter())?;
        if packed {
            // One two-row GEMM for all three attention projections. The exported
            // encoder uses bias-free Q/K/V, unlike the duplex heads.
            for i in 0..n(&c, "num_hidden_layers") {
                let base = format!("layers.{i}.self_attn");
                let mut parts = Vec::new();
                for which in ["q", "k", "v"] {
                    let key = format!("{base}.{which}_proj");
                    ensure!(
                        !w.w.contains_key(&format!("{key}.bias")),
                        "unexpected QKV bias"
                    );
                    parts.push(
                        w.w.remove(&format!("{key}.weight"))
                            .context("missing QKV weight")?,
                    );
                }
                w.w.insert(
                    format!("{base}.qkv.weight"),
                    ops::concatenate_axis(&parts, 0)?,
                );
            }
            // Keep normalisation, depthwise convolution, attention scores,
            // persistent history and residuals in FP32.
            for (name, value) in &mut w.w {
                if name.starts_with("layers.")
                    && (value.ndim() == 2 && name.ends_with(".weight")
                        || name.contains(".pointwise_conv"))
                {
                    *value = value.as_dtype(D::Float16)?;
                }
            }
            mlx_rs::transforms::eval(w.w.values())?;
        }
        let mut s = Self::frontend(&p, c, w, relative_keys, packed)?;
        for _ in 0..n(&root, "encoder_prime_frames") {
            s.step(&[0.; FRAME])?;
        }
        s.ready.clear();
        s.pcm
            .extend(vec![0.; FRAME * n(&root, "user_frame_lag") as usize]);
        Ok(s)
    }
    fn frontend(
        p: &Path,
        c: Value,
        w: Weights,
        relative_keys: Vec<A>,
        packed: bool,
    ) -> Result<Self> {
        let fft = FftPlanner::new().plan_fft_forward(512);
        Ok(Self {
            w,
            relative_keys,
            packed,
            window: std::array::from_fn(|i| {
                (0.5 - 0.5 * (std::f64::consts::TAU * i as f64 / 399.).cos()) as f32
            }),
            power: Vec::with_capacity(16 * 257),
            scratch: vec![Complex32::default(); fft.get_inplace_scratch_len()],
            c,
            filters: A::load_numpy(p.join("mel_filters.npy"))?.transpose()?,
            fft,
            pcm: vec![0.; 257],
            center: 257,
            seen: 0,
            buffers: HashMap::new(),
            ready: VecDeque::new(),
        })
    }
    fn mel(&mut self, count: usize) -> Result<A> {
        self.power.clear();
        for _ in 0..count {
            let mut z = [Complex32::default(); 512];
            for i in 0..400 {
                let j = self.center + i - 200;
                z[i + 56].re = (self.pcm[j] - 0.97 * self.pcm[j - 1]) * self.window[i];
            }
            self.fft.process_with_scratch(&mut z, &mut self.scratch);
            self.power.extend(z[..257].iter().map(|x| x.norm_sqr()));
            self.center += 160;
        }
        self.pcm.drain(..self.center - 257);
        self.center = 257;
        Ok(A::from_slice(&self.power, &[1, count as i32, 257])
            .matmul(&self.filters)?
            .add(array!(2f32.powi(-24)))?
            .log()?)
    }
    pub fn step(&mut self, samples: &[f32]) -> Result<Option<A>> {
        ensure!(samples.len() == FRAME, "expected 1280 samples");
        self.pcm.extend(samples);
        let m = if self.seen == 0 { 9 } else { 16 };
        if self.pcm.len() >= self.center + (m - 1) * 160 + 256 {
            let mel = self.mel(m)?;
            let y = self.encode(mel)?;
            y.eval()?;
            for j in 0..2 {
                self.ready.push_back(y.index((.., j..j + 1, ..)))
            }
        }
        Ok(self.ready.pop_front())
    }
    fn append(&mut self, key: String, x: &A, dim: i32, keep: i32) -> Result<A> {
        let mut shape = x.shape().to_vec();
        shape[dim as usize] = keep;
        let prev = match self.buffers.remove(&key) {
            Some(a) => a,
            None => ops::zeros_dtype(&shape, D::Float32)?,
        };
        let a = cat(&prev, x, dim)?;
        let tail = if dim == 2 {
            a.index((.., .., -keep.., ..))
        } else if shape.len() == 4 {
            a.index((.., -keep.., .., ..))
        } else {
            a.index((.., -keep.., ..))
        };
        self.buffers.insert(key, tail);
        Ok(a)
    }
    fn subsample(&mut self, mel: A) -> Result<A> {
        let mut x = mel.reshape(&[1, -1, 128, 1])?;
        for idx in 0..3 {
            let p = if idx == 0 {
                "subsampling.conv_in".into()
            } else {
                format!("subsampling.layers.{}.depthwise_conv", idx - 1)
            };
            let (t, f, c) = (x.dim(1), x.dim(2), x.dim(3));
            let zero = |size| ops::zeros_dtype(&[1, t, size, c], D::Float32);
            let z = cat(&cat(&zero(2)?, &x, 2)?, &zero(1)?, 2)?;
            let mut b = self.append(p.clone(), &z, 1, 1)?;
            if self.seen == 0 {
                b = cat(&ops::zeros_dtype(&[1, 1, f + 3, c], D::Float32)?, &b, 1)?
            }
            x = ops::conv2d(b, self.w.at(&format!("{p}.weight")), (2, 2), None, None, c)?
                .add(self.w.at(&format!("{p}.bias")))?;
            if idx > 0 {
                let p = format!("subsampling.layers.{}.pointwise_conv", idx - 1);
                x = ops::conv2d(x, self.w.at(&format!("{p}.weight")), None, None, None, None)?
                    .add(self.w.at(&format!("{p}.bias")))?;
            }
            x = nn::relu(x)?;
        }
        x = self.w.linear(
            "subsampling.linear",
            &x.transpose_axes(&[0, 1, 3, 2])?.reshape(&[1, 2, -1])?,
        )?;
        Ok(x)
    }
    fn encode(&mut self, mel: A) -> Result<A> {
        let mut x = self.subsample(mel)?;
        let hist = n(&self.c, "sliding_window") - 1;
        let l = hist + 2;
        let mask = A::from_slice(
            &(0..l)
                .map(|j| if j + self.seen < hist { -1e9f32 } else { 0. })
                .collect::<Vec<_>>(),
            &[l],
        );
        for i in 0..n(&self.c, "num_hidden_layers") {
            #[cfg(test)]
            block_probe::input(i, &x, &mask, &self.buffers);
            x = self.encoder_block(i, x, &mask)?;
            #[cfg(test)]
            block_probe::output(i, &x, &self.buffers);
        }
        self.seen += 2;
        Ok(x)
    }
    fn encoder_block(&mut self, i: i32, mut x: A, mask: &A) -> Result<A> {
        let h = n(&self.c, "num_attention_heads");
        let d = n(&self.c, "hidden_size");
        let r = d / h;
        let hist = n(&self.c, "sliding_window") - 1;
        let l = hist + 2;
        let p = format!("layers.{i}");
        x = self.ff(&p, 1, &x)?;
        let a = self.w.norm(&format!("{p}.norm_self_att"), &x)?;
        let att = format!("{p}.self_attn");
        let proj = |s: &str| -> Result<A> {
            Ok(self
                .w
                .linear(&format!("{att}.{s}_proj"), &a)?
                .reshape(&[1, 2, h, r])?
                .transpose_axes(&[0, 2, 1, 3])?)
        };
        let (q, k, v) = if self.packed {
            let qkv = self
                .w
                .mixed_linear(&format!("{att}.qkv"), &a)?
                .reshape(&[1, 2, 3, h, r])?
                .transpose_axes(&[2, 0, 3, 1, 4])?;
            (qkv.index(0), qkv.index(1), qkv.index(2))
        } else {
            (proj("q")?, proj("k")?, proj("v")?)
        };
        let k = self.append(format!("k{i}"), &k, 2, hist)?;
        let v = self.append(format!("v{i}"), &v, 2, hist)?;
        let bias = |s: &str| self.w.at(&format!("{att}.bias_{s}")).reshape(&[1, h, 1, r]);
        let rel = &self.relative_keys[i as usize];
        let bd = q.add(bias("v")?)?.matmul(rel)?;
        // Relative shift for a two-frame query: row zero starts one column later.
        let bd = cat(
            &bd.index((.., .., 0..1, 1..l + 1)),
            &bd.index((.., .., 1..2, ..l)),
            2,
        )?;
        let scores = q
            .add(bias("u")?)?
            .matmul(k.transpose_axes(&[0, 1, 3, 2])?)?
            .add(bd)?
            .multiply(array!(1. / (r as f32).sqrt()))?
            .add(mask)?;
        let y = ops::softmax_axis(scores, -1, None)?
            .matmul(v)?
            .transpose_axes(&[0, 2, 1, 3])?
            .reshape(&[1, 2, d])?;
        x = x.add(self.w.mixed_linear(&format!("{att}.o_proj"), &y)?)?;
        let c = format!("{p}.conv");
        let z = self.w.norm(&format!("{p}.norm_conv"), &x)?;
        let z = self.pointwise(&c, 1, &z)?;
        let z = z
            .index((.., .., ..d))
            .multiply(nn::sigmoid(z.index((.., .., d..)))?)?;
        let b = self.append(c.clone(), &z, 1, n(&self.c, "conv_kernel_size") - 1)?;
        let z = ops::conv1d(
            b,
            self.w.at(&format!("{c}.depthwise_conv_weight")),
            1,
            0,
            1,
            d,
        )?;
        let z = self.pointwise(&c, 2, &nn::silu(self.w.norm(&format!("{c}.norm"), &z)?)?)?;
        x = self
            .w
            .norm(&format!("{p}.norm_out"), &self.ff(&p, 2, &x.add(z)?)?)?;
        Ok(x)
    }
    fn pointwise(&self, prefix: &str, index: i32, x: &A) -> Result<A> {
        let weight = self
            .w
            .at(&format!("{prefix}.pointwise_conv{index}_weight"))
            .index((.., 0, ..));
        if self.packed {
            return crate::projection::project(x, &weight);
        }
        Ok(x.matmul(weight.transpose()?)?)
    }
    fn ff(&self, p: &str, i: i32, x: &A) -> Result<A> {
        let a = self.w.norm(&format!("{p}.norm_feed_forward{i}"), x)?;
        #[cfg(test)]
        probe::record(&a);
        let b = nn::silu(
            self.w
                .mixed_linear(&format!("{p}.feed_forward{i}.linear1"), &a)?,
        )?;
        Ok(x.add(
            self.w
                .mixed_linear(&format!("{p}.feed_forward{i}.linear2"), &b)?
                .multiply(array!(0.5f32))?,
        )?)
    }
}

#[test]
#[ignore = "requires local Amphion weights, Accelerate and Metal"]
fn listener_contention() -> Result<()> {
    use crate::thinker::{Cache, Thinker};
    use std::{sync::mpsc, time::Instant};
    let dir = std::path::PathBuf::from(std::env::var("FVOICE_MODEL")?);
    let pcm = crate::audio::read(Path::new("validation/question.wav"), 16000)?;
    let mut gpu = Listener::load_with_precision(&dir, false)?;
    let mut expected = Vec::new();
    for f in pcm.chunks_exact(FRAME).take(16) {
        if let Some(a) = gpu.step(f)? {
            expected.extend_from_slice(a.as_slice::<f32>());
        }
    }
    drop(gpu);
    let (request, jobs) = mpsc::sync_channel::<()>(0);
    let (done, results) = mpsc::channel();
    let path = dir.clone();
    let cpu = std::thread::spawn(move || -> Result<()> {
        mlx_rs::with_new_default_stream(mlx_rs::Stream::cpu(), || -> Result<()> {
            let mut l = Listener::load_with_precision(&path, false)?;
            let mut actual = Vec::new();
            for f in pcm.chunks_exact(FRAME).take(16) {
                if let Some(a) = l.step(f)? {
                    actual.extend_from_slice(a.as_slice::<f32>());
                }
            }
            assert_eq!(actual.len(), expected.len());
            let rmse = (actual
                .iter()
                .zip(expected)
                .map(|(a, b)| (a - b).powi(2))
                .sum::<f32>()
                / actual.len() as f32)
                .sqrt();
            eprintln!("CPU vs GPU encoder RMSE {rmse}");
            assert!(rmse < 0.01);
            let bytes: usize = l.w.w.values().map(A::nbytes).sum();
            while jobs.recv().is_ok() {
                let start = Instant::now();
                for _ in 0..2 {
                    l.step(&[0.; FRAME])?;
                }
                let ms = start.elapsed().as_secs_f64() * 1000.;
                done.send((ms, bytes))?;
            }
            Ok(())
        })
    });
    let measure = |times: &[f64]| times.iter().sum::<f64>() / times.len() as f64;
    let mut times = vec![];
    let mut footprint = 0;
    for _ in 0..10 {
        request.send(())?;
        let (ms, bytes) = results.recv()?;
        times.push(ms);
        footprint = bytes;
        if times.len() == 10 {
            eprintln!(
                "CPU pair mean {:.2}ms, {:.2} GB/s weights",
                measure(&times),
                bytes as f64 / measure(&times) / 1e6
            );
        }
    }
    let lm = Thinker::load(&dir)?;
    let mut cache = Cache::default();
    lm.tokens(&lm.ids("Hello")?, &mut cache)?;
    lm.tokens(&[42], &mut cache)?;
    for overlap in [false, true] {
        let mut gpu = vec![];
        times.clear();
        for _ in 0..12 {
            if overlap {
                request.send(())?;
            }
            let start = Instant::now();
            for _ in 0..2 {
                lm.tokens(&[42], &mut cache)?;
            }
            gpu.push(start.elapsed().as_secs_f64() * 500.);
            if overlap {
                times.push(results.recv()?.0);
            }
        }
        eprintln!("overlap={overlap} Thinker {:.2}ms/token", measure(&gpu));
        if overlap {
            eprintln!(
                "concurrent CPU pair {:.2}ms, {:.2} GB/s weights",
                measure(&times),
                footprint as f64 / measure(&times) / 1e6
            );
        }
    }
    drop(request);
    cpu.join().unwrap()
}

#[cfg(test)]
mod probe;

#[cfg(test)]
mod block_probe;

pub mod ane;
