// Isolate the two feed-forward projections from attention, layer norm and residuals.
use super::*;
use std::{cell::RefCell, time::Instant};

thread_local! {
    static CAPTURE: RefCell<Option<Vec<A>>> = const { RefCell::new(None) };
}

pub(super) fn record(input: &A) {
    CAPTURE.with(|slot| {
        if let Some(xs) = &mut *slot.borrow_mut() {
            xs.push(input.clone());
        }
    });
}

fn project(l: &Listener, p: &str, x: &A) -> Result<A> {
    let h = nn::silu(l.w.mixed_linear(&format!("{p}.linear1"), x)?)?;
    l.w.mixed_linear(&format!("{p}.linear2"), &h)
}

#[test]
#[ignore = "requires real Listener weights and Metal"]
fn listener_ff_probe() -> Result<()> {
    let dir = std::env::var("FVOICE_MODEL")?;
    let out = std::path::PathBuf::from(std::env::var("FVOICE_PROBE")?);
    let mut listener = Listener::load(Path::new(&dir))?;
    let pcm = crate::audio::read(Path::new("validation/question.wav"), 16000)?;
    let names: Vec<_> = (0..24)
        .flat_map(|i| (1..=2).map(move |j| format!("layers.{i}.feed_forward{j}")))
        .collect();
    let mut inputs = Vec::new();
    for frame in pcm.chunks_exact(FRAME) {
        CAPTURE.with(|s| *s.borrow_mut() = Some(Vec::new()));
        listener.step(frame)?;
        let group = CAPTURE.with(|s| s.take().unwrap());
        if !group.is_empty() {
            ensure!(group.len() == names.len(), "unexpected Listener depth");
            inputs.push(group);
        }
    }
    ensure!(inputs.len() >= 12, "short input");
    let selected = [0usize, 1, 22, 23, 46, 47];
    for i in 0..names.len() {
        for j in 1..=2 {
            let w = listener.w.at(&format!("{}.linear{j}.weight", names[i]));
            ensure!(w.dtype() == D::Float16, "expected packed weights");
            w.save_numpy(out.join(format!("w{i}-{j}.npy")))?;
        }
        for (k, group) in inputs.iter().enumerate() {
            let x = &group[i];
            let y = project(&listener, &names[i], x)?;
            for (label, array) in [("x", x), ("y", &y)] {
                ensure!(
                    array.shape() == [1, 2, 1024] && array.dtype() == D::Float32,
                    "bad shape"
                );
                array.save_numpy(out.join(format!("{label}{i}-{k}.npy")))?;
            }
        }
    }
    std::fs::write(out.join("count"), inputs.len().to_string())?;
    let all: Vec<_> = (0..48).collect();
    for group in [selected.as_slice(), all.as_slice()] {
        for fence in [false, true] {
            for pass in 0..15 {
                let xs = &inputs[pass % inputs.len()];
                let mut ys = Vec::with_capacity(group.len());
                let start = Instant::now();
                for &i in group {
                    let y = project(&listener, &names[i], &xs[i])?;
                    if fence {
                        y.eval()?;
                    }
                    ys.push(y);
                }
                if !fence {
                    mlx_rs::transforms::eval(&ys)?;
                }
                let ms = start.elapsed().as_secs_f64() * 1e3;
                if pass >= 3 {
                    eprintln!(
                        "metal,{},{},{},{ms:.5}",
                        group.len(),
                        if fence { "serial" } else { "grouped" },
                        pass - 3
                    );
                }
            }
        }
    }
    Ok(())
}
