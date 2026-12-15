use super::*;
use std::ffi::{c_char, c_void, CString};
use std::ptr::NonNull;

extern "C" {
    fn encoder_create(path: *const c_char, seed: *const f32, count: usize) -> *mut c_void;
    fn encoder_run(ptr: *mut c_void, x: *const f32, y: *mut f32, commit: i32) -> i32;
    fn encoder_free(ptr: *mut c_void);
}

pub struct Encoder {
    handle: NonNull<c_void>,
    front: Listener,
    pending: Option<Vec<f32>>,
}
// The handle is exclusively owned and all predictions are serial.
unsafe impl Send for Encoder {}
impl Drop for Encoder {
    fn drop(&mut self) {
        unsafe { encoder_free(self.handle.as_ptr()) }
    }
}
impl Encoder {
    pub fn new(mut front: Listener, path: &Path) -> Result<Self> {
        ensure!(
            front.seen >= 56 && front.ready.is_empty() && front.relative_keys.len() == 24,
            "expected fully primed 24-layer listener"
        );
        let mut seed = Vec::new();
        for i in 0..24 {
            for key in [format!("k{i}"), format!("v{i}"), format!("layers.{i}.conv")] {
                let mut a = front
                    .buffers
                    .remove(&key)
                    .context("missing encoder state")?;
                if a.ndim() == 3 {
                    a = a.transpose_axes(&[0, 2, 1])?;
                }
                let a = a.contiguous()?;
                a.eval()?;
                seed.extend_from_slice(a.as_slice::<f32>());
            }
        }
        ensure!(seed.len() == 24 * (2 * 57344 + 8192));
        front.relative_keys.clear();
        front.w.w.retain(|k, _| k.starts_with("subsampling."));
        let path = CString::new(path.as_os_str().as_encoded_bytes())?;
        let handle =
            NonNull::new(unsafe { encoder_create(path.as_ptr(), seed.as_ptr(), seed.len()) })
                .context("loading ANE Listener")?;
        let enc = Self {
            handle,
            front,
            pending: None,
        };
        Ok(enc)
    }
    pub(crate) fn warmup(&mut self) -> Result<A> {
        let mut warm = self.front.clone();
        let y = self.predict(&Self::features(&mut warm, &[0.; FRAME])?, false)?;
        Ok(A::from_slice(&y[..1024], &[1, 1, 1024]))
    }
    fn features(front: &mut Listener, pcm: &[f32]) -> Result<Vec<f32>> {
        mlx_rs::with_new_default_stream(mlx_rs::Stream::cpu(), || {
            front.pcm.extend_from_slice(pcm);
            ensure!(
                front.pcm.len() >= front.center + 15 * 160 + 256,
                "unexpected Listener alignment"
            );
            let mel = front.mel(16)?;
            let x = front.subsample(mel)?.contiguous()?;
            x.eval()?;
            Ok(x.as_slice::<f32>().to_vec())
        })
    }
    fn predict(&mut self, x: &[f32], commit: bool) -> Result<Vec<f32>> {
        ensure!(x.len() == 2048);
        let mut y = vec![0f32; 2048];
        let status = unsafe {
            encoder_run(
                self.handle.as_ptr(),
                x.as_ptr(),
                y.as_mut_ptr(),
                commit.into(),
            )
        };
        ensure!(
            status == 0 && y.iter().all(|v| v.is_finite()),
            "ANE Listener prediction failed"
        );
        Ok(y)
    }
    /// The primed Listener produces two rows without needing the next PCM
    /// frame. Its second row is still delivered normally on the next step.
    pub fn preview(&self) -> Option<&[f32]> {
        self.pending.as_deref()
    }
    pub fn step(&mut self, pcm: &[f32]) -> Result<Vec<f32>> {
        ensure!(pcm.len() == FRAME);
        if let Some(row) = self.pending.take() {
            self.front.pcm.extend_from_slice(pcm);
            return Ok(row);
        }
        let x = Self::features(&mut self.front, pcm)?;
        let mut y = self.predict(&x, true)?;
        self.pending = Some(y.split_off(1024));
        Ok(y)
    }
}

#[test]
#[ignore = "requires 4B model and compiled Core ML stacks"]
fn stack_parity() -> Result<()> {
    let mut gpu = Listener::load(Path::new(&std::env::var("FVOICE_MODEL")?))?;
    let mut ane = Encoder::new(
        gpu.clone(),
        Path::new(&std::env::var("FVOICE_ANE_LISTENER")?),
    )?;
    ane.warmup()?;
    let pcm = crate::audio::read(Path::new("validation/interrupt.wav"), 16000)?;
    let (mut power, mut error, mut worst) = (0f64, 0f64, 0f64);
    for (i, frame) in pcm.chunks_exact(FRAME).cycle().take(160).enumerate() {
        let expected = gpu.step(frame)?.context("missing row")?.contiguous()?;
        expected.eval()?;
        let start = std::time::Instant::now();
        let row = ane.step(frame)?;
        let ms = start.elapsed().as_secs_f64() * 1e3;
        let mut e = 0.;
        let mut p = 0.;
        for (&x, y) in expected.as_slice::<f32>().iter().zip(row) {
            e += ((x - y) as f64).powi(2);
            p += (x as f64).powi(2);
        }
        worst = worst.max((e / p).sqrt());
        error += e;
        power += p;
        eprintln!("stack,{i},{ms:.4},{:.7}", (e / p).sqrt());
    }
    eprintln!("overall L2 {} worst row {}", (error / power).sqrt(), worst);
    ensure!((error / power).sqrt() < 0.05, "large encoder drift");
    Ok(())
}
