pub use anyhow::{ensure, Context, Result};
pub use mlx_rs::{
    array, fast, nn,
    ops::{self, indexing::IndexOp},
    Array as A, Dtype as D,
};
pub use serde_json::Value;
pub use std::{collections::HashMap, path::Path};
pub fn config(p: impl AsRef<Path>) -> Result<Value> {
    Ok(serde_json::from_slice(&std::fs::read(p)?)?)
}
pub fn n(c: &Value, k: &str) -> i32 {
    c[k].as_i64()
        .unwrap_or_else(|| panic!("missing dimension {k}")) as i32
}
pub fn cat(x: &A, y: &A, d: i32) -> Result<A> {
    Ok(ops::concatenate_axis(&[x, y], d)?)
}
pub struct Weights {
    pub w: HashMap<String, A>,
    pub group: i32,
}
impl Weights {
    pub fn load(p: impl AsRef<Path>) -> Result<Self> {
        let w = A::load_safetensors(p)?;
        Ok(Self { w, group: 64 })
    }
    pub fn at(&self, k: &str) -> &A {
        self.w
            .get(k)
            .unwrap_or_else(|| panic!("missing weight {k}"))
    }
    pub fn linear(&self, p: &str, x: &A) -> Result<A> {
        let w = self.at(&format!("{p}.weight"));
        if let Some(s) = self.w.get(&format!("{p}.scales")) {
            return Ok(ops::quantized_matmul(
                x,
                w,
                s,
                self.at(&format!("{p}.biases")),
                true,
                self.group,
                4,
                "affine",
            )?);
        }
        let y = x.matmul(w.transpose()?)?;
        Ok(if let Some(b) = self.w.get(&format!("{p}.bias")) {
            y.add(b)?
        } else {
            y
        })
    }
    pub fn norm(&self, p: &str, x: &A) -> Result<A> {
        Ok(fast::layer_norm(
            x,
            self.at(&format!("{p}.weight")),
            self.at(&format!("{p}.bias")),
            1e-5,
        )?)
    }
    pub fn rms(&self, p: &str, x: &A) -> Result<A> {
        Ok(fast::rms_norm(x, self.at(&format!("{p}.weight")), 1e-6)?)
    }
}

// The linked MLX Metal runtime shares command encoders between host threads.
// Yield the device to capture between codec steps, including during backpressure.
static GPU: std::sync::Mutex<()> = std::sync::Mutex::new(());
static FRAME_WAITING: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
pub(crate) fn acquire(frame: bool) -> std::sync::MutexGuard<'static, ()> {
    use std::sync::atomic::Ordering::SeqCst;
    if frame {
        FRAME_WAITING.store(true, SeqCst)
    } else {
        while FRAME_WAITING.load(SeqCst) {
            std::thread::yield_now()
        }
    }
    let guard = GPU.lock().unwrap_or_else(|p| p.into_inner());
    if frame {
        FRAME_WAITING.store(false, SeqCst)
    }
    guard
}
