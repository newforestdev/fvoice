use crate::runtime::*;
use rustfft::{num_complex::Complex32, FftPlanner};
use std::collections::VecDeque;
pub const FRAME: usize = 1280;
pub struct Listener {
    w: Weights,
    c: Value,
    filters: A,
    fft: std::sync::Arc<dyn rustfft::Fft<f32>>,
    pcm: Vec<f32>,
    center: usize,
    seen: i32,
    buffers: HashMap<String, A>,
    ready: VecDeque<A>,
    pos: A,
}
impl Listener {
    pub fn load(dir: &Path) -> Result<Self> {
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
        let mut s = Self {
            w: Weights::load(p.join("encoder_mlx.safetensors"))?,
            c,
            filters: A::load_numpy(p.join("mel_filters.npy"))?.transpose()?,
            fft: FftPlanner::new().plan_fft_forward(512),
            pcm: vec![0.; 257],
            center: 257,
            seen: 0,
            buffers: HashMap::new(),
            ready: VecDeque::new(),
            pos: A::from_slice(&pe, &[1, 2 * len - 1, d]),
        };
        for _ in 0..n(&root, "encoder_prime_frames") {
            s.step(&[0.; FRAME])?;
        }
        s.ready.clear();
        s.pcm
            .extend(vec![0.; FRAME * n(&root, "user_frame_lag") as usize]);
        Ok(s)
    }
    fn mel(&mut self, count: usize) -> Result<A> {
        let mut power = Vec::with_capacity(count * 257);
        for _ in 0..count {
            let mut z = [Complex32::default(); 512];
            for i in 0..400 {
                let j = self.center + i - 200;
                z[i + 56].re = (self.pcm[j] - 0.97 * self.pcm[j - 1])
                    * (0.5 - 0.5 * (std::f64::consts::TAU * i as f64 / 399.).cos()) as f32;
            }
            self.fft.process(&mut z);
            power.extend(z[..257].iter().map(|x| x.norm_sqr()));
            self.center += 160;
        }
        self.pcm.drain(..self.center - 257);
        self.center = 257;
        Ok(A::from_slice(&power, &[1, count as i32, 257])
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
    fn encode(&mut self, mel: A) -> Result<A> {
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
        let h = n(&self.c, "num_attention_heads");
        let d = n(&self.c, "hidden_size");
        let r = d / h;
        let hist = n(&self.c, "sliding_window") - 1;
        let l = hist + 2;
        let mask = A::from_slice(
            &(0..l)
                .map(|j| if j + self.seen < hist { -1e9f32 } else { 0. })
                .collect::<Vec<_>>(),
            &[l],
        );
        for i in 0..n(&self.c, "num_hidden_layers") {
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
            let (q, k, v) = (proj("q")?, proj("k")?, proj("v")?);
            let k = self.append(format!("k{i}"), &k, 2, hist)?;
            let v = self.append(format!("v{i}"), &v, 2, hist)?;
            let bias = |s: &str| self.w.at(&format!("{att}.bias_{s}")).reshape(&[1, h, 1, r]);
            let rel = self
                .w
                .linear(&format!("{att}.relative_k_proj"), &self.pos)?
                .reshape(&[1, -1, h, r])?
                .transpose_axes(&[0, 2, 3, 1])?;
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
                .add(&mask)?;
            let y = ops::softmax_axis(scores, -1, None)?
                .matmul(v)?
                .transpose_axes(&[0, 2, 1, 3])?
                .reshape(&[1, 2, d])?;
            x = x.add(self.w.linear(&format!("{att}.o_proj"), &y)?)?;
            let c = format!("{p}.conv");
            let z = self.w.norm(&format!("{p}.norm_conv"), &x)?;
            let z = z.matmul(
                self.w
                    .at(&format!("{c}.pointwise_conv1_weight"))
                    .index((.., 0, ..))
                    .transpose()?,
            )?;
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
            let z = nn::silu(self.w.norm(&format!("{c}.norm"), &z)?)?.matmul(
                self.w
                    .at(&format!("{c}.pointwise_conv2_weight"))
                    .index((.., 0, ..))
                    .transpose()?,
            )?;
            x = self
                .w
                .norm(&format!("{p}.norm_out"), &self.ff(&p, 2, &x.add(z)?)?)?;
        }
        self.seen += 2;
        Ok(x)
    }
    fn ff(&self, p: &str, i: i32, x: &A) -> Result<A> {
        let a = self.w.norm(&format!("{p}.norm_feed_forward{i}"), x)?;
        let b = nn::silu(self.w.linear(&format!("{p}.feed_forward{i}.linear1"), &a)?)?;
        Ok(x.add(
            self.w
                .linear(&format!("{p}.feed_forward{i}.linear2"), &b)?
                .multiply(array!(0.5f32))?,
        )?)
    }
}
