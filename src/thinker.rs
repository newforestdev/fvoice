use crate::runtime::*;
use tokenizers::Tokenizer;
pub struct Thinker {
    w: Weights,
    c: Value,
    pub tokenizer: Tokenizer,
}
#[derive(Default, Clone)]
pub struct Cache {
    pub pos: i32,
    states: HashMap<i32, (A, A)>,
}
impl Thinker {
    pub fn load(dir: &Path) -> Result<Self> {
        let p = dir.join("thinker_mlx");
        let c = config(p.join("config.json"))?;
        ensure!(
            c["quantization"]["bits"] == 4 && c["quantization"]["mode"] == "affine",
            "expected affine INT4"
        );
        let mut w = Weights::load(p.join("model.safetensors"))?;
        w.group = n(&c["quantization"], "group_size");
        let tokenizer =
            Tokenizer::from_file(p.join("tokenizer.json")).map_err(anyhow::Error::msg)?;
        Ok(Self { c, w, tokenizer })
    }
    pub fn ids(&self, s: &str) -> Result<Vec<u32>> {
        Ok(self
            .tokenizer
            .encode(s, false)
            .map_err(anyhow::Error::msg)?
            .get_ids()
            .to_vec())
    }
    pub fn decode(&self, ids: &[u32]) -> Result<String> {
        self.tokenizer.decode(ids, true).map_err(anyhow::Error::msg)
    }
    pub fn embed(&self, ids: &[u32]) -> Result<A> {
        let i = A::from_slice(ids, &[ids.len() as i32]);
        let row = |name: &str| {
            self.w
                .at(&format!("language_model.model.embed_tokens.{name}"))
                .take_axis(&i, 0)
        };
        Ok(ops::dequantize(
            row("weight")?,
            row("scales")?,
            row("biases")?,
            self.w.group,
            4,
            "affine",
        )?
        .reshape(&[1, -1, n(&self.c, "hidden_size")])?)
    }
    fn attention(&self, x: &A, p: &str, i: i32, cache: &mut Cache) -> Result<A> {
        let t = x.dim(1);
        let d = n(&self.c, "head_dim");
        let h = n(&self.c, "num_attention_heads");
        let proj = |name: &str| self.w.linear(&format!("{p}.self_attn.{name}_proj"), x);
        let qg = proj("q")?.reshape(&[1, t, h, d * 2])?;
        let gate = nn::sigmoid(qg.index((.., .., .., d..)).reshape(&[1, t, -1])?)?;
        let rope = |name: &str, z: A| -> Result<A> {
            let a = self
                .w
                .rms(&format!("{p}.self_attn.{name}_norm"), &z)?
                .transpose_axes(&[0, 2, 1, 3])?;
            Ok(fast::rope(
                a,
                (d as f64 * self.c["partial_rotary_factor"].as_f64().unwrap()) as i32,
                false,
                self.c["rope_parameters"]["rope_theta"].as_f64().unwrap() as f32,
                1.,
                cache.pos,
                None,
            )?)
        };
        let q = rope("q", qg.index((.., .., .., ..d)))?;
        let mut k = rope("k", proj("k")?.reshape(&[1, t, -1, d])?)?;
        let mut v = proj("v")?
            .reshape(&[1, t, -1, d])?
            .transpose_axes(&[0, 2, 1, 3])?;
        if let Some((a, b)) = cache.states.get(&i) {
            k = cat(a, &k, 2)?;
            v = cat(b, &v, 2)?
        }
        let y = fast::scaled_dot_product_attention(
            q,
            &k,
            &v,
            1. / (d as f32).sqrt(),
            fast::ScaledDotProductAttentionMask::Causal,
        )?
        .transpose_axes(&[0, 2, 1, 3])?
        .reshape(&[1, t, -1])?;
        // Keep the initial system tokens and a sliding suffix. RoPE uses absolute positions.
        if k.dim(2) > 4096 {
            let trim = |z: &A| {
                cat(
                    &z.index((.., .., ..128, ..)),
                    &z.index((.., .., -3840.., ..)),
                    2,
                )
            };
            k = trim(&k)?;
            v = trim(&v)?;
        }
        cache.states.insert(i, (k, v));
        self.w
            .linear(&format!("{p}.self_attn.o_proj"), &y.multiply(gate)?)
    }
    fn delta(&self, x: &A, p: &str, i: i32, cache: &mut Cache) -> Result<A> {
        let p = format!("{p}.linear_attn");
        let w = |name: &str| self.w.at(&format!("{p}.{name}"));
        let proj = |name: &str| self.w.linear(&format!("{p}.in_proj_{name}"), x);
        let (t, h, g, d, v) = (
            x.dim(1),
            n(&self.c, "linear_num_value_heads"),
            n(&self.c, "linear_num_key_heads"),
            n(&self.c, "linear_key_head_dim"),
            n(&self.c, "linear_value_head_dim"),
        );
        let width = g * d * 2 + h * v;
        let left = n(&self.c, "linear_conv_kernel_dim") - 1;
        let (prev, mut state) = match cache.states.remove(&i) {
            Some(s) => s,
            None => (
                ops::zeros_dtype(&[1, left, width], x.dtype())?,
                ops::zeros_dtype(&[h, v, d], D::Float32)?,
            ),
        };
        let buf = cat(&prev, &proj("qkv")?, 1)?;
        let mix = nn::silu(ops::conv1d(&buf, w("conv1d.weight"), 1, 0, 1, width)?)?;
        let norm = |a: A, scale: f32| -> Result<A> {
            let b = a.reshape(&[t, g, 1, d])?;
            let u = fast::rms_norm(&b, ops::ones_dtype(&[d], x.dtype())?, 1e-6 / d as f32)?
                .multiply(array!(scale))?;
            Ok(ops::broadcast_to(&u, &[t, g, h / g, d])?
                .reshape(&[t, h, 1, d])?
                .as_dtype(D::Float32)?)
        };
        let q = norm(mix.index((.., .., ..g * d)), 1. / d as f32)?;
        let k = norm(
            mix.index((.., .., g * d..2 * g * d)),
            1. / (d as f32).sqrt(),
        )?;
        let val = mix
            .index((.., .., 2 * g * d..))
            .reshape(&[t, h, v, 1])?
            .as_dtype(D::Float32)?;
        let beta = nn::sigmoid(proj("b")?)?.reshape(&[t, h, 1, 1])?;
        let a = nn::softplus(proj("a")?.add(w("dt_bias"))?)?;
        let decay = a
            .multiply(w("A_log").as_dtype(D::Float32)?.exp()?)?
            .negative()?
            .exp()?
            .reshape(&[t, h, 1, 1])?;
        let mut ys = vec![];
        for j in 0..t {
            let key = k.index(j);
            state = state.multiply(decay.index(j))?;
            let err = val
                .index(j)
                .subtract(state.multiply(&key)?.sum_axis(-1, true)?)?
                .multiply(beta.index(j))?;
            state = state.add(err.multiply(key)?)?;
            ys.push(state.multiply(q.index(j))?.sum_axis(-1, false)?);
            if j % 16 == 15 {
                mlx_rs::transforms::async_eval([&state])?;
            }
        }
        cache
            .states
            .insert(i, (buf.index((.., -left.., ..)), state));
        let y = ops::concatenate_axis(&ys, 0)?
            .reshape(&[1, t, h, v])?
            .as_dtype(x.dtype())?;
        let y = self.w.rms(&format!("{p}.norm"), &y)?.reshape(&[1, t, -1])?;
        let z = nn::silu(proj("z")?.as_dtype(D::Float32)?)?;
        self.w.linear(
            &format!("{p}.out_proj"),
            &y.multiply(z)?.as_dtype(x.dtype())?,
        )
    }
    pub fn forward(&self, emb: &A, cache: &mut Cache) -> Result<(A, A)> {
        let mut x = emb.as_dtype(D::Bfloat16)?;
        for i in 0..n(&self.c, "num_hidden_layers") {
            let p = format!("language_model.model.layers.{i}");
            let a = self.w.rms(&format!("{p}.input_layernorm"), &x)?;
            let y = if self.c["layer_types"][i as usize] == "full_attention" {
                self.attention(&a, &p, i, cache)?
            } else {
                self.delta(&a, &p, i, cache)?
            };
            x = x.add(y)?;
            let a = self.w.rms(&format!("{p}.post_attention_layernorm"), &x)?;
            let f = |name: &str| self.w.linear(&format!("{p}.mlp.{name}_proj"), &a);
            let m = nn::silu(f("gate")?)?.multiply(f("up")?)?;
            x = x.add(self.w.linear(&format!("{p}.mlp.down_proj"), &m)?)?;
        }
        cache.pos += x.dim(1);
        let hidden = self
            .w
            .rms("language_model.model.norm", &x.index((.., -1.., ..)))?;
        let logits = self
            .w
            .linear("language_model.lm_head", &hidden)?
            .reshape(&[-1])?
            .as_dtype(D::Float32)?;
        logits.eval()?;
        Ok((hidden, logits))
    }
    pub fn tokens(&self, ids: &[u32], cache: &mut Cache) -> Result<A> {
        let mut result = None;
        for chunk in ids.chunks(64) {
            result = Some(self.forward(&self.embed(chunk)?, cache)?.1)
        }
        result.context("empty input")
    }
}
pub fn best(x: &A) -> Result<u32> {
    Ok(ops::indexing::argmax(x, false)?.item::<u32>())
}
