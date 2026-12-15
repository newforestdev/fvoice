use crate::runtime::*;
#[derive(Clone)]
struct YieldLayer {
    bias: A,
    kv: Option<A>,
}

#[derive(Clone)]
pub struct Heads {
    incremental: Vec<YieldLayer>,
    w: Weights,
    window: i32,
    ywindow: i32,
    history: Option<A>,
    audio: Option<A>,
    biases: HashMap<String, A>,
}
impl Heads {
    pub fn load(dir: &Path) -> Result<Self> {
        Self::load_options(dir, true, true)
    }
    fn load_options(dir: &Path, cache: bool, half: bool) -> Result<Self> {
        let c = config(dir.join("amphionlive.json"))?;
        ensure!(
            c["open_user_norm"] == false && c["decode_preset"]["yield_readout"] == "real",
            "expected real yield preset"
        );
        let mut w = Weights::load(dir.join("duplex_heads.safetensors"))?;
        let cfg = &c["yield_audio_config"];
        let mut incremental = Vec::new();
        // The last query depends on one additional band of history per layer.
        // A shorter outer window would require replaying the truncated edge.
        let mut receptive = 1;
        for i in 0..n(cfg, "num_layers") {
            let rel = w.at(&format!("audio_yield_head.layers.{i}.relative_bias"));
            let width = rel.dim(1);
            receptive += width - 1;
            let order: Vec<_> = (0..width).rev().collect();
            let bias = rel
                .take_axis(A::from_slice(&order, &[width]), 1)?
                .reshape(&[1, rel.dim(0), 1, width])?;
            incremental.push(YieldLayer { bias, kv: None });
        }
        if receptive > n(cfg, "window_frames") || !cache {
            incremental.clear();
        } else if half {
            for (name, weight) in &mut w.w {
                if name.starts_with("audio_yield_head.layers.")
                    && name.ends_with(".weight")
                    && weight.ndim() == 2
                {
                    *weight = weight.as_dtype(D::Float16)?;
                }
            }
        }
        Ok(Self {
            incremental,
            w,
            window: n(&c, "fusion_window_frames"),
            ywindow: n(&c["yield_audio_config"], "window_frames"),
            history: None,
            audio: None,
            biases: HashMap::new(),
        })
    }
    pub fn control(&self) -> Result<A> {
        Ok(self
            .w
            .at("control_embedding.weight")
            .index(0)
            .reshape(&[1, 1, -1])?)
    }
    pub fn project(&self, x: &A) -> Result<A> {
        self.w.linear(
            "audio_proj.fc2",
            &nn::gelu(
                self.w
                    .linear("audio_proj.fc1", &self.w.norm("audio_proj.norm", x)?)?,
            )?,
        )
    }
    fn band(&mut self, p: &str, mut x: A, steady: i32) -> Result<A> {
        let t = x.dim(1);
        let d = x.dim(2);
        for i in 0.. {
            let p = format!("{p}.{i}");
            let Some(rel) = self.w.w.get(&format!("{p}.relative_bias")) else {
                ensure!(i > 0, "missing banded weights");
                break;
            };
            let h = rel.dim(0);
            let r = d / h;
            // Only retain steady-state shapes. Prefill and replay vary in length.
            let bias = if let Some(b) = self.biases.get(&p).filter(|_| t == steady) {
                b.clone()
            } else {
                let mut indices = Vec::with_capacity((t * t) as usize);
                let mut mask = Vec::with_capacity((t * t) as usize);
                for a in 0..t {
                    for b in 0..t {
                        indices.push((a - b).clamp(0, rel.dim(1) - 1));
                        mask.push(if (0..rel.dim(1)).contains(&(a - b)) {
                            0f32
                        } else {
                            -1e9
                        });
                    }
                }
                let bias = rel
                    .take_axis(A::from_slice(&indices, &[t, t]), 1)?
                    .add(A::from_slice(&mask, &[t, t]))?
                    .reshape(&[1, h, t, t])?;
                if t == steady {
                    self.biases.insert(p.clone(), bias.clone());
                }
                bias
            };
            let qkv = self
                .w
                .linear(
                    &format!("{p}.qkv"),
                    &self.w.norm(&format!("{p}.norm1"), &x)?,
                )?
                .reshape(&[1, t, 3, h, r])?
                .transpose_axes(&[2, 0, 3, 1, 4])?;
            let a = fast::scaled_dot_product_attention(
                qkv.index(0),
                qkv.index(1),
                qkv.index(2),
                1. / (r as f32).sqrt(),
                &bias,
            )?
            .transpose_axes(&[0, 2, 1, 3])?
            .reshape(&[1, t, d])?;
            x = x.add(self.w.linear(&format!("{p}.out_proj"), &a)?)?;
            let z = self.w.norm(&format!("{p}.norm2"), &x)?;
            x = x.add(self.w.linear(
                &format!("{p}.linear2"),
                &nn::gelu(self.w.linear(&format!("{p}.linear1"), &z)?)?,
            )?)?;
        }
        Ok(x)
    }
    fn append(history: &mut Option<A>, z: A, window: i32) -> Result<A> {
        let seq = if let Some(prev) = history {
            cat(prev, &z, 1)?
        } else {
            z
        };
        *history = Some(seq.index((.., (seq.dim(1) - window + 1).max(0).., ..)));
        Ok(seq)
    }
    pub fn fuse(&mut self, text: &A, user: &A, closed: bool) -> Result<A> {
        let c = if closed { user } else { text };
        let z = self
            .w
            .linear("fusion.carrier_proj", c)?
            .add(self.w.linear("fusion.user_proj", user)?)?;
        let seq = Self::append(&mut self.history, z, self.window)?;
        let prefix = ops::broadcast_to(
            self.w.at("fusion.window_pad"),
            &[1, self.window - 1, seq.dim(2)],
        )?;
        let y = self
            .band(
                "fusion.window_transformer",
                cat(&prefix, &seq, 1)?,
                2 * self.window - 1,
            )?
            .index((.., -c.dim(1).., ..));
        let mut out = c.clone();
        if !closed {
            out = out.add(user.multiply(self.w.at("fusion.open_user_scale"))?)?
        }
        Ok(out.add(
            self.w
                .linear("fusion.up_proj", &self.w.norm("fusion.norm", &y)?)?
                .multiply(self.w.at("fusion.residual_scale"))?,
        )?)
    }
    fn yield_project(&self, p: &str, x: &A) -> Result<A> {
        self.w.linear(
            &format!("audio_yield_head.{p}.1"),
            &self.w.norm(&format!("audio_yield_head.{p}.0"), x)?,
        )
    }
    fn yield_audio(&mut self, audio: A) -> Result<A> {
        if self.incremental.is_empty() {
            let seq = Self::append(&mut self.audio, audio, self.ywindow)?;
            return Ok(self
                .band("audio_yield_head.layers", seq, self.ywindow)?
                .index((.., -1.., ..)));
        }
        let mut x = audio;
        let d = x.dim(2);
        for (i, layer) in self.incremental.iter_mut().enumerate() {
            let p = format!("audio_yield_head.layers.{i}");
            let h = layer.bias.dim(1);
            let width = layer.bias.dim(3);
            let r = d / h;
            let a = self.w.norm(&format!("{p}.norm1"), &x)?;
            let qkv = self.w.mixed_linear(&format!("{p}.qkv"), &a)?;
            let q = qkv.index((.., .., ..d)).reshape(&[1, h, 1, r])?;
            let kv = Self::append(&mut layer.kv, qkv.index((.., .., d..)), width)?;
            let t = kv.dim(1);
            let kv = kv
                .reshape(&[1, t, 2, h, r])?
                .transpose_axes(&[2, 0, 3, 1, 4])?;
            let bias = layer.bias.index((.., .., .., width - t..));
            let a = fast::scaled_dot_product_attention(
                q,
                kv.index(0),
                kv.index(1),
                1. / (r as f32).sqrt(),
                &bias,
            )?
            .reshape(&[1, 1, d])?;
            x = x.add(self.w.mixed_linear(&format!("{p}.out_proj"), &a)?)?;
            let z = self.w.norm(&format!("{p}.norm2"), &x)?;
            x = x.add(self.w.mixed_linear(
                &format!("{p}.linear2"),
                &nn::gelu(self.w.mixed_linear(&format!("{p}.linear1"), &z)?)?,
            )?)?;
        }
        Ok(x)
    }
    pub fn yield_logit(&mut self, hidden: &A, enc: &A) -> Result<f32> {
        let h = hidden.as_dtype(D::Float32)?;
        let audio = self.yield_project("audio_proj", enc)?;
        let thinker = self.yield_project("thinker_proj", &h)?;
        let mut a = None;
        for j in 0..audio.dim(1) {
            a = Some(self.yield_audio(audio.index((.., j..j + 1, ..)))?);
        }
        let a = a.context("empty yield input")?;
        let z = cat(&thinker, &a, -1)?;
        let z = nn::gelu(self.yield_project("readout", &z)?)?;
        let score = self
            .w
            .linear("audio_yield_head.readout.3", &z)?
            .add(self.w.linear("control_head", &h)?.index((.., .., 0)))?;
        Ok(score.item::<f32>())
    }
}

#[test]
#[ignore = "requires local Amphion model and Metal"]
fn cached_bias_parity() -> Result<()> {
    let mut heads = Heads::load_options(Path::new(&std::env::var("FVOICE_MODEL")?), false, false)?;
    let enc = A::from_slice(
        &(0..1024).map(|i| (i as f32).sin()).collect::<Vec<_>>(),
        &[1, 1, 1024],
    );
    let user = heads.project(&enc)?;
    let text = heads.control()?;
    // Prime the two histories in a single batch, then compare identical
    // inputs and histories with newly computed and retained biases.
    let repeat = |a: &A, n: i32| ops::broadcast_to(a, &[1, n, a.dim(2)]);
    heads
        .fuse(
            &repeat(&text, heads.window - 1)?,
            &repeat(&user, heads.window - 1)?,
            false,
        )?
        .eval()?;
    heads.yield_logit(&text, &repeat(&enc, heads.ywindow - 1)?)?;
    let history = heads.history.clone();
    let audio = heads.audio.clone();
    let expected = heads.fuse(&text, &user, true)?;
    let score = heads.yield_logit(&expected, &enc)?;
    assert!(!heads.biases.is_empty());
    heads.history = history;
    heads.audio = audio;
    let actual = heads.fuse(&text, &user, true)?;
    assert_eq!(score, heads.yield_logit(&actual, &enc)?);
    assert_eq!(expected.as_slice::<f32>(), actual.as_slice::<f32>());
    Ok(())
}

#[test]
#[ignore = "requires local Amphion model and Metal"]
fn yield_window_parity() -> Result<()> {
    let path = std::env::var("FVOICE_MODEL")?;
    let dir = Path::new(&path);
    let mut reference = Heads::load_options(dir, false, false)?;
    let mut cached = Heads::load_options(dir, true, true)?;
    ensure!(
        !cached.incremental.is_empty(),
        "incremental yield unavailable"
    );
    let hidden = reference.control()?;
    let mut peak = 0f32;
    for frame in 0..(reference.ywindow * 2 + 1) {
        let values = (0..1024)
            .map(|i| ((i * 43 + frame * 137) % 251) as f32 / 125. - 1.)
            .collect::<Vec<_>>();
        let enc = A::from_slice(&values, &[1, 1, 1024]);
        let a = reference.yield_logit(&hidden, &enc)?;
        let b = cached.yield_logit(&hidden, &enc)?;
        ensure!(a.is_finite() && b.is_finite(), "non-finite yield");
        peak = peak.max((a - b).abs());
        for layer in &cached.incremental {
            assert_eq!(
                layer.kv.as_ref().unwrap().dim(1),
                (frame + 1).min(layer.bias.dim(3) - 1)
            );
        }
    }
    eprintln!("max yield logit error {peak}");
    ensure!(peak < 0.02, "yield cache diverged");
    Ok(())
}
