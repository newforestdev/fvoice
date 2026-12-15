use crate::runtime::*;
use tokenizers::Tokenizer;
pub struct Thinker {
    w: Weights,
    c: Value,
    pub tokenizer: Tokenizer,
    fused_delta: bool,
    norm_weight: Option<A>,
    gated_attention: bool,
    rope_dims: i32,
    rope_theta: f32,
    output: &'static str,
}
#[derive(Default, Clone)]
pub struct Cache {
    pub pos: i32,
    states: HashMap<i32, (A, A)>,
    attention: HashMap<i32, KvCache>,
}

// Block growth lets MLX donate the previous buffer to slice_update when
// uniquely owned. Only expose filled positions, including on a cache fork.
#[derive(Clone, Default)]
struct KvCache {
    buffers: Option<(A, A)>,
    used: i32,
}
impl KvCache {
    fn append(&mut self, k: A, v: A) -> Result<(A, A)> {
        use mlx_rs::ops::indexing::TryIndexMutOp;
        let start = self.used;
        let end = start + k.dim(2);
        let (mut keys, mut values) = match self.buffers.take() {
            Some((keys, values)) => (keys, values),
            None => {
                let shape = [1, k.dim(1), ((end + 127) / 128) * 128, k.dim(3)];
                (
                    ops::zeros_dtype(&shape, k.dtype())?,
                    ops::zeros_dtype(&shape, v.dtype())?,
                )
            }
        };
        if end > keys.dim(2) {
            let extra = ((end - keys.dim(2) + 127) / 128) * 128;
            let pad = ops::zeros_dtype(&[1, k.dim(1), extra, k.dim(3)], k.dtype())?;
            keys = cat(&keys, &pad, 2)?;
            values = cat(&values, &pad, 2)?;
        }
        keys.try_index_mut((.., .., start..end, ..), &k)?;
        values.try_index_mut((.., .., start..end, ..), &v)?;
        let visible = (
            keys.index((.., .., ..end, ..)),
            values.index((.., .., ..end, ..)),
        );
        if end > 4096 {
            // Score the crossing token(s) against the full history first.
            let trim = |z: &A| {
                cat(
                    &z.index((.., .., ..128, ..)),
                    &z.index((.., .., -3840.., ..)),
                    2,
                )
            };
            self.buffers = Some((trim(&visible.0)?, trim(&visible.1)?));
            self.used = 3968;
        } else {
            self.buffers = Some((keys, values));
            self.used = end;
        }
        Ok(visible)
    }
}

impl Cache {
    // All KV tensors already contain the second row. Only expose it if the
    // speculative PAD and audio input are confirmed on the next call.
    pub(crate) fn retain_first(&mut self) -> Self {
        debug_assert!(self.states.is_empty());
        let both = self.clone();
        self.pos -= 1;
        for kv in self.attention.values_mut() {
            kv.used -= 1;
        }
        both
    }
}

impl Thinker {
    pub(crate) fn can_pair(&self, cache: &Cache) -> bool {
        // DeltaNet state cannot be truncated. Avoid the rolling-window cut too.
        !self.gated_attention
            && cache.states.is_empty()
            && cache.attention.len() == n(&self.c, "num_hidden_layers") as usize
            && cache.attention.values().all(|kv| kv.used <= 4094)
    }
    pub fn load(dir: &Path) -> Result<Self> {
        let p = dir.join("thinker_mlx");
        let c = config(p.join("config.json"))?;
        ensure!(
            c["quantization"]["bits"] == 4 && c["quantization"]["mode"] == "affine",
            "expected affine INT4"
        );
        let gated_attention = match c["model_type"].as_str() {
            Some("qwen3_5") => true,
            Some("qwen3") => false,
            other => anyhow::bail!("unsupported Thinker architecture {other:?}"),
        };
        let mut w = Weights::load(p.join("model.safetensors"))?;
        // Qwen3 exports omit the language_model wrapper.
        if !gated_attention {
            w.w =
                w.w.into_iter()
                    .map(|(k, v)| (format!("language_model.{k}"), v))
                    .collect();
        }
        let output = if c["tie_word_embeddings"] == true {
            "language_model.model.embed_tokens"
        } else {
            "language_model.lm_head"
        };
        ensure!(
            w.w.contains_key(&format!("{output}.weight")),
            "missing Thinker output weights"
        );
        w.group = n(&c["quantization"], "group_size");
        for i in 0..n(&c, "num_hidden_layers") {
            let p = format!("language_model.model.layers.{i}.linear_attn");
            if let Some(log) = w.w.remove(&format!("{p}.A_log")) {
                w.w.insert(format!("{p}.decay"), log.as_dtype(D::Float32)?.exp()?);
            }
        }
        let norm_weight = if gated_attention {
            Some(ops::ones_dtype(
                &[n(&c, "linear_key_head_dim")],
                D::Bfloat16,
            )?)
        } else {
            None
        };
        let rope_dims =
            (n(&c, "head_dim") as f64 * c["partial_rotary_factor"].as_f64().unwrap_or(1.0)) as i32;
        let rope_theta = c["rope_parameters"]["rope_theta"]
            .as_f64()
            .context("missing rope_theta")? as f32;
        let tokenizer =
            Tokenizer::from_file(p.join("tokenizer.json")).map_err(anyhow::Error::msg)?;
        Ok(Self {
            c,
            w,
            tokenizer,
            norm_weight,
            gated_attention,
            rope_dims,
            rope_theta,
            output,
            fused_delta: true,
        })
    }
    pub fn is_eos(&self, id: u32) -> bool {
        let eos = &self.c["eos_token_id"];
        eos == id
            || eos
                .as_array()
                .is_some_and(|ids| ids.iter().any(|v| v == id))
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
        let q = proj("q")?;
        let (q, gate) = if self.gated_attention {
            let qg = q.reshape(&[1, t, h, d * 2])?;
            let gate = nn::sigmoid(qg.index((.., .., .., d..)).reshape(&[1, t, -1])?)?;
            (qg.index((.., .., .., ..d)), Some(gate))
        } else {
            (q.reshape(&[1, t, h, d])?, None)
        };
        let rope = |name: &str, z: A| -> Result<A> {
            let a = self
                .w
                .rms(&format!("{p}.self_attn.{name}_norm"), &z)?
                .transpose_axes(&[0, 2, 1, 3])?;
            Ok(fast::rope(
                a,
                self.rope_dims,
                false,
                self.rope_theta,
                1.,
                cache.pos,
                None,
            )?)
        };
        let q = rope("q", q)?;
        let k = rope("k", proj("k")?.reshape(&[1, t, -1, d])?)?;
        let v = proj("v")?
            .reshape(&[1, t, -1, d])?
            .transpose_axes(&[0, 2, 1, 3])?;
        let (k, v) = cache.attention.entry(i).or_default().append(k, v)?;
        let y = fast::scaled_dot_product_attention(
            q,
            &k,
            &v,
            1. / (d as f32).sqrt(),
            fast::ScaledDotProductAttentionMask::Causal,
        )?
        .transpose_axes(&[0, 2, 1, 3])?
        .reshape(&[1, t, -1])?;
        let y = if let Some(gate) = gate {
            y.multiply(gate)?
        } else {
            y
        };
        self.w.linear(&format!("{p}.self_attn.o_proj"), &y)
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
        let grouped = self.fused_delta && d == 128 && v == 128;
        let norm = |a: A, scale: f32| -> Result<A> {
            let b = a.reshape(&[t, g, 1, d])?;
            let u = fast::rms_norm(
                &b,
                self.norm_weight.as_ref().context("missing delta norm")?,
                1e-6 / d as f32,
            )?
            .multiply(array!(scale))?;
            if grouped {
                return Ok(u);
            }
            Ok(ops::broadcast_to(&u, &[t, g, h / g, d])?
                .reshape(&[t, h, 1, d])?
                .as_dtype(D::Float32)?)
        };
        let q = norm(mix.index((.., .., ..g * d)), 1. / d as f32)?;
        let k = norm(
            mix.index((.., .., g * d..2 * g * d)),
            1. / (d as f32).sqrt(),
        )?;
        let val = mix.index((.., .., 2 * g * d..)).reshape(&[t, h, v, 1])?;
        let beta = nn::sigmoid(proj("b")?)?.reshape(&[t, h, 1, 1])?;
        let a = nn::softplus(proj("a")?.add(w("dt_bias"))?)?;
        let decay = a
            .multiply(w("decay"))?
            .negative()?
            .exp()?
            .reshape(&[t, h, 1, 1])?;
        let y = if grouped {
            let (updated, readout) = crate::delta::step(&state, &k, &q, &val, &decay, &beta)?;
            state = updated;
            readout
        } else {
            let val = val.as_dtype(D::Float32)?;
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
            ops::concatenate_axis(&ys, 0)?
        };
        cache
            .states
            .insert(i, (buf.index((.., -left.., ..)), state));
        let y = y.reshape(&[1, t, h, v])?.as_dtype(x.dtype())?;
        let y = self.w.rms(&format!("{p}.norm"), &y)?.reshape(&[1, t, -1])?;
        let z = proj("z")?.as_dtype(D::Float32)?;
        self.w.linear(
            &format!("{p}.out_proj"),
            &Self::gated(&y, &z)?.as_dtype(x.dtype())?,
        )
    }
    fn gated(x: &A, z: &A) -> Result<A> {
        let gate = |(x, z): (&A, &A)| z.multiply(nn::sigmoid(z)?)?.multiply(x);
        let mut compiled = mlx_rs::transforms::compile::compile(gate, true);
        Ok(compiled((x, z))?)
    }
    fn mlp(&self, a: &A, p: &str) -> Result<A> {
        let f = |name: &str| self.w.linear(&format!("{p}.mlp.{name}_proj"), a);
        let m = Self::gated(&f("up")?, &f("gate")?)?;
        self.w.linear(&format!("{p}.mlp.down_proj"), &m)
    }
    fn hidden_rows(&self, emb: &A, cache: &mut Cache, rows: i32) -> Result<A> {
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
            x = x.add(self.mlp(&a, &p)?)?;
        }
        cache.pos += x.dim(1);
        let hidden = self
            .w
            .rms("language_model.model.norm", &x.index((.., -rows.., ..)))?;
        Ok(hidden)
    }
    fn hidden(&self, emb: &A, cache: &mut Cache) -> Result<A> {
        self.hidden_rows(emb, cache, 1)
    }
    pub(crate) fn forward_pair(&self, emb: &A, cache: &mut Cache) -> Result<[(A, A); 2]> {
        ensure!(emb.dim(1) == 2 && self.can_pair(cache));
        let hidden = self.hidden_rows(emb, cache, 2)?;
        let logits = self
            .w
            .linear(self.output, &hidden)?
            .as_dtype(D::Float32)?
            .reshape(&[2, -1])?;
        logits.eval()?;
        Ok([
            (hidden.index((.., 0..1, ..)), logits.index(0)),
            (hidden.index((.., 1..2, ..)), logits.index(1)),
        ])
    }
    // Replay and intermediate context chunks advance state without consuming
    // logits. Complete their lazy work in the caller's scheduling slot.
    pub(crate) fn advance(&self, emb: &A, cache: &mut Cache) -> Result<()> {
        self.hidden(emb, cache)?.eval()?;
        Ok(())
    }
    pub fn forward(&self, emb: &A, cache: &mut Cache) -> Result<(A, A)> {
        let hidden = self.hidden(emb, cache)?;
        let logits = self
            .w
            .linear(self.output, &hidden)?
            .reshape(&[-1])?
            .as_dtype(D::Float32)?;
        logits.eval()?;
        Ok((hidden, logits))
    }
    pub fn tokens(&self, ids: &[u32], cache: &mut Cache) -> Result<A> {
        let mut chunks = ids.chunks(64);
        let last = chunks.next_back().context("empty input")?;
        for chunk in chunks {
            self.advance(&self.embed(chunk)?, cache)?;
        }
        Ok(self.forward(&self.embed(last)?, cache)?.1)
    }
}
pub fn best(x: &A) -> Result<u32> {
    Ok(ops::indexing::argmax(x, false)?.item::<u32>())
}

#[test]
#[ignore = "requires local Amphion model and Metal"]
fn decode_parity() -> Result<()> {
    let mut lm = Thinker::load(Path::new(&std::env::var("FVOICE_MODEL")?))?;
    let mut reference = Cache::default();
    let prompt = lm.ids("What is the capital of France? Please answer in one short sentence.")?;
    lm.fused_delta = false;
    let mut logits = lm.tokens(&prompt, &mut reference)?;
    let mut fused = Cache::default();
    lm.fused_delta = true;
    let actual = lm.tokens(&prompt, &mut fused)?;
    assert!(
        logits.as_slice::<f32>() == actual.as_slice::<f32>(),
        "prefill logits mismatch"
    );
    for (layer, (_, state)) in &reference.states {
        let actual = &fused.states[layer].1;
        assert!(
            state.as_slice::<f32>().iter().eq(actual.as_slice::<f32>()),
            "prefill state mismatch at layer {layer}"
        );
    }
    let mut times = [std::time::Duration::ZERO; 2];
    for i in 0..21 {
        let id = best(&logits)?;
        let mut outputs = vec![];
        for j in [i % 2, 1 - i % 2] {
            lm.fused_delta = j == 1;
            let start = std::time::Instant::now();
            let out = lm.tokens(&[id], if j == 1 { &mut fused } else { &mut reference })?;
            if i > 0 {
                times[j] += start.elapsed();
            }
            outputs.push(out);
        }
        assert!(
            outputs[0].as_slice::<f32>() == outputs[1].as_slice::<f32>(),
            "logit mismatch at step {i}"
        );
        logits = outputs.pop().unwrap();
    }
    eprintln!("20 tokens reference {:?}, fused {:?}", times[0], times[1]);
    Ok(())
}

#[cfg(test)]
mod bench;
