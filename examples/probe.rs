use speech::{fusion::*, listener::*, runtime::*, thinker::*};
fn show(k: &str, x: &A) -> Result<()> {
    let f = x.as_dtype(D::Float32)?.reshape(&[-1])?;
    let s = f.as_slice::<f32>();
    println!(
        "{k} {:?} {:?} norm {}",
        x.shape(),
        &s[..5],
        s.iter().map(|x| x * x).sum::<f32>().sqrt()
    );
    Ok(())
}
fn main() -> Result<()> {
    let p = Path::new("../AmphionLive/mac/models/AmphionLive-1.0-9B-MLX-4bit");
    let mut l = Listener::load(p)?;
    let mut a = None;
    for i in 0..4 {
        a = l.step(
            &(0..FRAME)
                .map(|j| (((i * FRAME + j) as f64 * 0.075).sin() * 0.15) as f32)
                .collect::<Vec<_>>(),
        )?;
    }
    let a = a.unwrap();
    show("encoder", &a)?;
    let mut f = Heads::load(p)?;
    let u = f.project(&a)?;
    show("project", &u)?;
    let y = f.fuse(&u, &u, true)?;
    show("fusion", &y)?;
    let m = Thinker::load(p)?;
    let ids = m.ids(
        "<|im_start|>user\nWhat is two plus two?<|im_end|><|im_start|>assistant\n<think></think>",
    )?;
    println!("{ids:?}");
    let mut cache = Cache::default();
    let (h, z) = m.forward(&m.embed(&ids)?, &mut cache)?;
    show("h", &h)?;
    show("logits", &z)?;
    println!("best {} yield {}", best(&z)?, f.yield_logit(&h, &a)?);
    let mut c = Cache::default();
    for &id in &ids {
        let _ = m.tokens(&[id], &mut c)?;
    }
    let (_, z) = m.forward(&y, &mut cache)?;
    let (_, b) = m.forward(&y, &mut c)?;
    show("incremental", &z)?;
    show("single", &b)?;
    println!("{} {}", best(&z)?, best(&b)?);
    Ok(())
}
