use super::*;
use std::ffi::{c_char, c_void, CString};
use std::ptr::NonNull;

extern "C" {
    fn encoder_create(path: *const c_char, seed: *const f32, count: usize) -> *mut c_void;
    fn encoder_run(ptr: *mut c_void, x: *const f32, y: *mut f32, commit: i32) -> i32;
    fn encoder_free(ptr: *mut c_void);
}

fn source_stamp(dir: &Path) -> Result<HashMap<String, String>> {
    use std::os::unix::fs::MetadataExt;
    let mut stamp = HashMap::new();
    for name in [
        "amphionlive.json",
        "encoder/config.json",
        "encoder/mel_filters.npy",
        "encoder/encoder_mlx.safetensors",
    ] {
        let m = dir.join(name).metadata()?;
        stamp.insert(
            name.into(),
            format!(
                "{}:{}:{}:{}:{}",
                m.dev(),
                m.ino(),
                m.len(),
                m.mtime(),
                m.mtime_nsec()
            ),
        );
    }
    Ok(stamp)
}

fn save_front(
    file: &Path,
    stamp: &HashMap<String, String>,
    front: &Listener,
    seed: &[f32],
) -> Result<()> {
    let mut arrays = front.w.w.clone();
    for (key, value) in &front.buffers {
        arrays.insert(format!("history.{key}"), value.contiguous()?);
    }
    arrays.insert("seed".into(), A::from_slice(seed, &[seed.len() as i32]));
    arrays.insert(
        "alignment".into(),
        A::from_slice(&[front.seen, front.pcm.len() as i32], &[2]),
    );
    let temp = file.with_extension(format!("{}.safetensors", std::process::id()));
    A::save_safetensors(&arrays, Some(stamp), &temp)?;
    std::fs::rename(temp, file)?;
    Ok(())
}

fn restore_front(
    dir: &Path,
    file: &Path,
    stamp: &HashMap<String, String>,
) -> Result<(Listener, Vec<f32>)> {
    let (mut arrays, meta) = A::load_safetensors_with_metadata(file)?;
    ensure!(&meta == stamp);
    let seed = arrays.remove("seed").context("missing seed")?;
    let alignment = arrays.remove("alignment").context("missing alignment")?;
    ensure!(seed.dtype() == D::Float32 && seed.shape() == [24 * (2 * 57344 + 8192)]);
    ensure!(alignment.dtype() == D::Int32 && alignment.shape() == [2]);
    alignment.eval()?;
    let [seen, pcm]: [i32; 2] = alignment.as_slice::<i32>().try_into()?;
    // The first feature calculation appends one real frame before reading 16 windows.
    let required = 257 + 15 * 160 + 256;
    ensure!(seen >= 56 && (required - FRAME as i32..=8192).contains(&pcm));
    let mut history = HashMap::new();
    for name in [
        "subsampling.conv_in",
        "subsampling.layers.0.depthwise_conv",
        "subsampling.layers.1.depthwise_conv",
    ] {
        history.insert(
            name.to_owned(),
            arrays
                .remove(&format!("history.{name}"))
                .context("missing history")?,
        );
    }
    for name in [
        "conv_in",
        "layers.0.depthwise_conv",
        "layers.1.depthwise_conv",
        "layers.0.pointwise_conv",
        "layers.1.pointwise_conv",
        "linear",
    ] {
        for suffix in ["weight", "bias"] {
            ensure!(arrays.contains_key(&format!("subsampling.{name}.{suffix}")));
        }
    }
    mlx_rs::transforms::eval(arrays.values().chain(history.values()).chain([&seed]))?;
    let p = dir.join("encoder");
    let c = config(p.join("config.json"))?["encoder_config"].clone();
    let mut front = Listener::frontend(
        &p,
        c,
        Weights {
            w: arrays,
            group: 64,
        },
        vec![],
        true,
    )?;
    front.buffers = history;
    front.seen = seen;
    front.pcm.resize(pcm as usize, 0.);
    Ok((front, seed.as_slice::<f32>().to_vec()))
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
    pub fn load(dir: &Path, path: &Path) -> Result<Self> {
        // Only the deterministic silence prefix is cached, never live audio.
        let file = path.join("silence-v1.safetensors");
        let stamp = source_stamp(dir)?;
        let (front, seed) = match restore_front(dir, &file, &stamp) {
            Ok(state) => {
                if profiling() {
                    eprintln!("Listener silence cache hit");
                }
                state
            }
            Err(_) => {
                eprintln!("Preparing Listener silence history...");
                let state = Self::prime(Listener::load(dir)?)?;
                if let Err(err) = save_front(&file, &stamp, &state.0, &state.1) {
                    eprintln!("Could not cache Listener silence history: {err}");
                }
                state
            }
        };
        Self::from_seed(front, path, &seed)
    }
    fn prime(mut front: Listener) -> Result<(Listener, Vec<f32>)> {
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
        Ok((front, seed))
    }
    fn from_seed(front: Listener, path: &Path, seed: &[f32]) -> Result<Self> {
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
    let (front, seed) = Encoder::prime(gpu.clone())?;
    let mut ane = Encoder::from_seed(
        front,
        Path::new(&std::env::var("FVOICE_ANE_LISTENER")?),
        &seed,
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
