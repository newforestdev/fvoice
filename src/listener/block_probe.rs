// Test-only capture for one real, fully primed streaming block.
use super::*;
use std::{cell::RefCell, time::Instant};

const INDEX: i32 = 11;

#[derive(Default)]
struct Sample {
    x: Option<A>,
    mask: Option<A>,
    past: Vec<A>,
    y: Option<A>,
    next: Vec<A>,
}

thread_local! {
    static CAPTURE: RefCell<Option<Vec<Sample>>> = const { RefCell::new(None) };
}

fn keys() -> [String; 3] {
    [
        format!("k{INDEX}"),
        format!("v{INDEX}"),
        format!("layers.{INDEX}.conv"),
    ]
}

fn state(buffers: &HashMap<String, A>) -> Vec<A> {
    keys().iter().map(|key| buffers[key].clone()).collect()
}

pub(super) fn input(i: i32, x: &A, mask: &A, buffers: &HashMap<String, A>) {
    if i == INDEX {
        CAPTURE.with(|c| {
            if let Some(samples) = &mut *c.borrow_mut() {
                samples.push(Sample {
                    x: Some(x.clone()),
                    mask: Some(mask.clone()),
                    past: state(buffers),
                    ..Default::default()
                });
            }
        });
    }
}
pub(super) fn output(i: i32, x: &A, buffers: &HashMap<String, A>) {
    if i == INDEX {
        CAPTURE.with(|c| {
            if let Some(samples) = &mut *c.borrow_mut() {
                let sample = samples.last_mut().unwrap();
                sample.y = Some(x.clone());
                sample.next = state(buffers);
            }
        });
    }
}

#[test]
#[ignore = "requires the 4B Listener weights and Metal"]
fn conformer_probe() -> Result<()> {
    let dir = std::env::var("FVOICE_MODEL")?;
    let out = std::path::PathBuf::from(std::env::var("FVOICE_PROBE")?);
    let mut l = Listener::load(Path::new(&dir))?;
    let pcm = crate::audio::read(Path::new("validation/question.wav"), 16000)?;
    let mut full = Vec::new();
    let mut baseline = l.clone();
    for frame in pcm.chunks_exact(FRAME).cycle().take(62) {
        let seen = baseline.seen;
        let t = Instant::now();
        baseline.step(frame)?;
        if baseline.seen != seen {
            full.push(t.elapsed().as_secs_f64() * 1e3);
        }
    }
    for ms in full.iter().skip(3) {
        eprintln!("metal,listener,{ms:.6}");
    }
    drop(baseline);
    CAPTURE.with(|c| *c.borrow_mut() = Some(Vec::new()));
    for frame in pcm.chunks_exact(FRAME).cycle().take(80) {
        l.step(frame)?;
    }
    let samples = CAPTURE.with(|c| c.take().unwrap());
    ensure!(samples.len() > 28, "need more than one attention window");
    std::fs::write(out.join("count"), samples.len().to_string())?;
    for (k, a) in &l.w.w {
        if let Some(key) = k.strip_prefix(&format!("layers.{INDEX}.")) {
            a.contiguous()?.save_numpy(out.join(format!("{key}.npy")))?;
        }
    }
    l.relative_keys[INDEX as usize]
        .contiguous()?
        .save_numpy(out.join("relative.npy"))?;
    for (j, s) in samples.iter().enumerate() {
        let write = |key: &str, a: &A| -> Result<()> {
            let a = if a.ndim() == 3 {
                a.transpose_axes(&[0, 2, 1])?
            } else {
                a.clone()
            };
            a.contiguous()?
                .save_numpy(out.join(format!("{key}-{j}.npy")))?;
            Ok(())
        };
        write("x", s.x.as_ref().unwrap())?;
        write("y", s.y.as_ref().unwrap())?;
        write("mask", s.mask.as_ref().unwrap())?;
        for i in 0..3 {
            write(&format!("past{i}"), &s.past[i])?;
            write(&format!("next{i}"), &s.next[i])?;
        }
    }
    for pass in 0..5 {
        for (j, s) in samples.iter().enumerate() {
            for (key, a) in keys().into_iter().zip(&s.past) {
                l.buffers.insert(key, a.clone());
            }
            let t = Instant::now();
            let y = l.encoder_block(
                INDEX,
                s.x.as_ref().unwrap().clone(),
                s.mask.as_ref().unwrap(),
            )?;
            let next = state(&l.buffers);
            mlx_rs::transforms::eval(std::iter::once(&y).chain(next.iter()))?;
            let ms = t.elapsed().as_secs_f64() * 1e3;
            if pass > 0 {
                eprintln!("metal,block,{ms:.6}");
            }
            if pass == 0 {
                ensure!(
                    y.as_slice::<f32>() == s.y.as_ref().unwrap().as_slice::<f32>(),
                    "Metal replay differed at {j}"
                );
            }
        }
    }
    Ok(())
}

#[test]
#[ignore = "exports all 24 packed blocks for Core ML"]
fn export_listener() -> Result<()> {
    let l = Listener::load(Path::new(&std::env::var("FVOICE_MODEL")?))?;
    let dir = std::path::PathBuf::from(std::env::var("FVOICE_ANE_LISTENER")?);
    ensure!(l.relative_keys.len() == 24);
    for (i, rel) in l.relative_keys.iter().enumerate() {
        let out = dir.join(i.to_string());
        std::fs::create_dir_all(&out)?;
        for (k, a) in &l.w.w {
            if let Some(key) = k.strip_prefix(&format!("layers.{i}.")) {
                a.contiguous()?.save_numpy(out.join(format!("{key}.npy")))?;
            }
        }
        rel.contiguous()?.save_numpy(out.join("relative.npy"))?;
    }
    Ok(())
}
