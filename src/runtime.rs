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
#[derive(Clone)]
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
    /// Dense projection with compact weights and FP32 output for the residual path.
    pub(crate) fn mixed_linear(&self, p: &str, x: &A) -> Result<A> {
        let w = self.at(&format!("{p}.weight"));
        let y = if w.dtype() == D::Float16 {
            crate::projection::project(x, w)?
        } else {
            x.matmul(w.transpose()?)?
        };
        Ok(match self.w.get(&format!("{p}.bias")) {
            Some(b) => y.add(b)?,
            None => y,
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
use std::sync::{Condvar, Mutex};
struct Scheduler {
    busy: bool,
    frames: usize,
    speech: usize,
    last_frame: bool,
}
static GPU: Mutex<Scheduler> = Mutex::new(Scheduler {
    busy: false,
    frames: 0,
    speech: 0,
    last_frame: false,
});
static READY: Condvar = Condvar::new();
pub(crate) struct Permit(());
impl Drop for Permit {
    fn drop(&mut self) {
        GPU.lock().unwrap().busy = false;
        READY.notify_all();
    }
}
pub(crate) fn frame_waiting() -> bool {
    GPU.lock().unwrap().frames != 0
}
pub(crate) fn acquire(frame: bool) -> Permit {
    let mut gpu = GPU.lock().unwrap();
    if frame {
        gpu.frames += 1;
    } else {
        gpu.speech += 1;
    }
    // A queued frame always follows a speech slot. Under sustained overload
    // reserve one slot for a waiting worker before the next frame can barge in.
    while gpu.busy || (gpu.frames > 0 && gpu.speech > 0 && frame == gpu.last_frame) {
        gpu = READY.wait(gpu).unwrap();
    }
    if frame {
        gpu.frames -= 1;
    } else {
        gpu.speech -= 1;
    }
    gpu.last_frame = frame;
    gpu.busy = true;
    Permit(())
}

pub fn profiling() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| std::env::var_os("FVOICE_PROFILE").is_some())
}
pub fn memory_snapshot(stage: &str) {
    let (mut active, mut cached, mut peak) = (0, 0, 0);
    unsafe {
        mlx_sys::mlx_get_active_memory(&mut active);
        mlx_sys::mlx_get_cache_memory(&mut cached);
        mlx_sys::mlx_get_peak_memory(&mut peak);
    }
    eprintln!("{stage} MLX bytes active={active} cached={cached} peak={peak}");
}

/// Ignore absent or stale local Core ML exports after a model update.
pub fn prepared(graph: &Path, weights: &Path) -> bool {
    let modified = |p: &Path| std::fs::metadata(p).and_then(|m| m.modified());
    matches!((modified(&graph.join("coremldata.bin")),modified(weights)),(Ok(built),Ok(source)) if built>=source)
}
