use crate::runtime::*;
pub struct Heads {
    w: Weights,
    window: i32,
    ywindow: i32,
    history: Option<A>,
    audio: Option<A>,
}
impl Heads {
    pub fn load(dir: &Path) -> Result<Self> {
        let c = config(dir.join("amphionlive.json"))?;
        ensure!(
            c["open_user_norm"] == false && c["decode_preset"]["yield_readout"] == "real",
            "expected real yield preset"
        );
        Ok(Self {
            w: Weights::load(dir.join("duplex_heads.safetensors"))?,
            window: n(&c, "fusion_window_frames"),
            ywindow: n(&c["yield_audio_config"], "window_frames"),
            history: None,
            audio: None,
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
    fn band(&self, p: &str, mut x: A) -> Result<A> {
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
            let mut indices = vec![];
            let mut mask = vec![];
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
            .band("fusion.window_transformer", cat(&prefix, &seq, 1)?)?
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
    pub fn yield_logit(&mut self, hidden: &A, enc: &A) -> Result<f32> {
        let h = hidden.as_dtype(D::Float32)?;
        let project = |p: &str, x: &A| {
            self.w.linear(
                &format!("audio_yield_head.{p}.1"),
                &self.w.norm(&format!("audio_yield_head.{p}.0"), x)?,
            )
        };
        let seq = Self::append(&mut self.audio, project("audio_proj", enc)?, self.ywindow)?;
        let a = self
            .band("audio_yield_head.layers", seq)?
            .index((.., -1.., ..));
        let z = cat(&project("thinker_proj", &h)?, &a, -1)?;
        let z = nn::gelu(project("readout", &z)?)?;
        let score = self
            .w
            .linear("audio_yield_head.readout.3", &z)?
            .add(self.w.linear("control_head", &h)?.index((.., .., 0)))?;
        Ok(score.item::<f32>())
    }
}
