// Isolated, opt-in Metal benchmark. Stage passes synchronize once per
// category and use independent layer inputs, not a sum of per-op fences.
use super::*;
use std::time::Instant;

fn measure(name: &str, count: usize, mut run: impl FnMut() -> Result<()>) -> Result<()> {
    run()?;
    let mut times = Vec::new();
    let mut wait = std::time::Duration::ZERO;
    for _ in 0..count {
        let waiting = Instant::now();
        let _guard = acquire(true);
        let t = Instant::now();
        wait += t - waiting;
        run()?;
        times.push(t.elapsed().as_secs_f64() * 1000.);
    }
    times.sort_by(f64::total_cmp);
    let mean = times.iter().sum::<f64>() / count as f64;
    eprintln!(
        "{name}: mean={mean:.3}ms p50={:.3}ms p95={:.3}ms rate={:.2}/s mean_gpu_wait={:.3}us",
        times[count.div_ceil(2) - 1],
        times[(count * 95).div_ceil(100) - 1],
        1000. / mean,
        wait.as_secs_f64() * 1e6 / count as f64
    );
    Ok(())
}

#[test]
#[ignore = "local Amphion model and Metal"]
fn thinker_benchmark() -> Result<()> {
    let start = Instant::now();
    let lm = Thinker::load(Path::new(&std::env::var("FVOICE_MODEL")?))?;
    let ids = lm.ids("What is the capital of France? Please answer in one short sentence.")?;
    let mut cache = Cache::default();
    let mut logits = lm.tokens(&ids, &mut cache)?;
    eprintln!(
        "load through first prefill {:?}, {} tokens",
        start.elapsed(),
        ids.len()
    );
    measure("prefill", 4, || {
        cache = Cache::default();
        logits = lm.tokens(&ids, &mut cache)?;
        Ok(())
    })?;
    let mut digest = Vec::new();
    measure("decode", 30, || {
        let token = best(&logits)?;
        logits = lm.tokens(&[token], &mut cache)?;
        digest.push(token);
        Ok(())
    })?;
    eprintln!("ids {digest:?}");
    if let Ok(path) = std::env::var("FVOICE_LOGITS") {
        logits.save_numpy(Path::new(&path))?;
    }
    memory_snapshot("decode");
    let x = lm.embed(&[digest[0]])?.as_dtype(D::Bfloat16)?;
    x.eval()?;
    let layers = n(&lm.c, "num_hidden_layers");
    for stage in ["delta", "attention", "mlp", "head"] {
        if stage == "delta" && !lm.gated_attention {
            continue;
        }
        measure(stage, 7, || {
            let mut out = Vec::new();
            if stage == "head" {
                out.push(lm.w.linear(lm.output, &x)?.as_dtype(D::Float32)?);
            } else {
                for i in 0..layers {
                    let p = format!("language_model.model.layers.{i}");
                    let att = lm.c["layer_types"][i as usize] == "full_attention";
                    let y = match stage {
                        "attention" if att => lm.attention(&x, &p, i, &mut cache)?,
                        "delta" if !att => lm.delta(&x, &p, i, &mut cache)?,
                        "mlp" => lm.mlp(&x, &p)?,
                        _ => continue,
                    };
                    out.push(y);
                }
            }
            mlx_rs::transforms::eval(out.iter())?;
            Ok(())
        })?;
    }
    let mut names: Vec<_> =
        lm.w.w
            .keys()
            .filter_map(|key| key.strip_suffix(".scales"))
            .filter(|s| *s == lm.output || !s.contains("embed_tokens"))
            .collect();
    names.sort();
    let weights: Vec<_> = names
        .iter()
        .map(|p| lm.w.at(&format!("{p}.weight")))
        .collect();
    let bytes = weights.iter().map(|w| w.nbytes()).sum::<usize>();
    let metadata = names
        .iter()
        .map(|p| {
            lm.w.at(&format!("{p}.scales")).nbytes() + lm.w.at(&format!("{p}.biases")).nbytes()
        })
        .sum::<usize>();
    eprintln!(
        "{} affine projections, {} packed bytes + {} scale/bias bytes",
        names.len(),
        bytes,
        metadata
    );
    // Qwen3 attention output projections can have a third input width.
    let mut inputs = HashMap::from([(x.dim(2), x)]);
    for w in &weights {
        let width = w.dim(1) * 8;
        if let std::collections::hash_map::Entry::Vacant(entry) = inputs.entry(width) {
            let input = ops::ones_dtype(&[1, 1, width], D::Bfloat16)?;
            input.eval()?;
            entry.insert(input);
        }
    }
    measure("affine", 6, || {
        let mut out = Vec::new();
        for (name, w) in names.iter().zip(&weights) {
            out.push(lm.w.linear(name, &inputs[&(w.dim(1) * 8)])?);
        }
        mlx_rs::transforms::eval(out.iter())?;
        Ok(())
    })?;
    measure("packed u32 read + sum", 6, || {
        let out = weights
            .iter()
            .map(|w| w.sum(false))
            .collect::<std::result::Result<Vec<_>, _>>()?;
        mlx_rs::transforms::eval(out.iter())?;
        Ok(())
    })?;
    Ok(())
}

#[test]
#[ignore = "Metal KV benchmark"]
fn cache_benchmark() -> Result<()> {
    // One KV pair per full-attention layer. Include slice evaluation, not attention.
    for blocked in [false, true] {
        let mut caches = vec![KvCache::default(); 8];
        for cache in &mut caches {
            let a = ops::ones_dtype(&[1, 4, 4000, 256], D::Bfloat16)?;
            let b = ops::zeros_dtype(a.shape(), D::Bfloat16)?;
            let (k, v) = cache.append(a, b)?;
            mlx_rs::transforms::eval([&k, &v])?;
        }
        let x = ops::ones_dtype(&[1, 4, 1, 256], D::Bfloat16)?;
        measure(if blocked { "block" } else { "concat" }, 24, || {
            let mut result = Vec::new();
            for cache in &mut caches {
                let (k, v) = if blocked {
                    cache.append(x.clone(), x.clone())?
                } else {
                    let (a, b) = cache.buffers.take().unwrap();
                    let k = cat(&a.index((.., .., ..cache.used, ..)), &x, 2)?;
                    let v = cat(&b.index((.., .., ..cache.used, ..)), &x, 2)?;
                    cache.buffers = Some((k.clone(), v.clone()));
                    cache.used += 1;
                    (k, v)
                };
                result.extend([k, v]);
            }
            mlx_rs::transforms::eval(result.iter())?;
            Ok(())
        })?;
    }
    Ok(())
}

#[test]
#[ignore = "Metal cache parity"]
fn cache_retention() -> Result<()> {
    let mut kv = KvCache::default();
    let mut expected = Vec::new();
    let mut pos = 0;
    for count in [64, 64, 1, 3967, 1, 64, 64, 15, 1] {
        let values = (pos..pos + count).map(|i| i as f32).collect::<Vec<_>>();
        pos += count;
        expected.extend_from_slice(&values);
        let x = A::from_slice(&values, &[1, 1, count, 1]);
        let (k, v) = kv.append(x.clone(), x.negative()?)?;
        mlx_rs::transforms::eval([&k, &v])?;
        assert_eq!(k.as_slice::<f32>(), expected);
        assert!(v
            .as_slice::<f32>()
            .iter()
            .zip(&expected)
            .all(|(a, b)| *a == -*b));
        if expected.len() > 4096 {
            expected.drain(128..expected.len() - 3840);
        }
        assert_eq!(kv.used as usize, expected.len());
    }
    Ok(())
}
