use crate::runtime::*;
use std::ffi::{c_char, c_void, CString};
use std::ptr::NonNull;

extern "C" {
    fn wave_create(root: *const c_char, seed: *const f32, count: usize) -> *mut c_void;
    fn wave_drop(handle: *mut c_void);
    fn wave_render(
        handle: *mut c_void,
        features: *const f32,
        frames: usize,
        pcm: *mut f32,
        reset: i32,
    ) -> i32;
}
pub struct Wave(NonNull<c_void>);
// Only the owning thread or its exclusive scoped worker accesses this handle.
unsafe impl Send for Wave {}
impl Drop for Wave {
    fn drop(&mut self) {
        unsafe { wave_drop(self.0.as_ptr()) }
    }
}
impl Wave {
    pub fn new(history: &[f32]) -> Result<Self> {
        let path = CString::new("target/ane")?;
        let ptr = unsafe { wave_create(path.as_ptr(), history.as_ptr(), history.len()) };
        Ok(Self(
            NonNull::new(ptr).context("could not load waveform models")?,
        ))
    }
    pub fn render(&mut self, features: &[f32], frames: usize, reset: bool) -> Result<Vec<f32>> {
        ensure!(
            (1..=4).contains(&frames) && features.len() == frames * 4096,
            "invalid waveform features"
        );
        let mut pcm = vec![0.; frames * 1920];
        let status = unsafe {
            wave_render(
                self.0.as_ptr(),
                features.as_ptr(),
                frames,
                pcm.as_mut_ptr(),
                reset.into(),
            )
        };
        ensure!(
            status == 0 && pcm.iter().all(|x| x.is_finite()),
            "waveform prediction failed"
        );
        Ok(pcm)
    }
}
