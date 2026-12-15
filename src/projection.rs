// Two encoder frames share one pass over each FP16 projection matrix.
// A SIMD group owns one output channel. Inputs and reductions stay FP32.
use crate::runtime::*;
use mlx_sys::*;
use std::ffi::CString;
const SOURCE: &str = r#"
    uint id = thread_position_in_grid.x;
    uint row = id / 32;
    uint lane = id % 32;
    uint width = weights_shape[1];
    bool paired = features_shape[1] == 2;
    float4 a = 0, b = 0;
    for (uint j = lane * 4; j < width; j += 128) {
        float4 w = float4(*(device const half4*)(weights + row * width + j));
        a += w * *(device const float4*)(features + j);
        if (paired) b += w * *(device const float4*)(features + width + j);
    }
    float x0 = metal::simd_sum(a.x + a.y + a.z + a.w);
    float x1 = metal::simd_sum(b.x + b.y + b.z + b.w);
    if (lane == 0) {
        result[row] = x0;
        if (paired) result[row + weights_shape[0]] = x1;
    }
"#;
struct Kernel(mlx_fast_metal_kernel);
impl Drop for Kernel {
    fn drop(&mut self) {
        unsafe {
            mlx_fast_metal_kernel_free(self.0);
        }
    }
}
impl Kernel {
    fn new() -> Self {
        unsafe {
            let inputs = mlx_vector_string_new();
            let outputs = mlx_vector_string_new();
            mlx_vector_string_append_value(inputs, c"features".as_ptr());
            mlx_vector_string_append_value(inputs, c"weights".as_ptr());
            mlx_vector_string_append_value(outputs, c"result".as_ptr());
            let kernel = mlx_fast_metal_kernel_new(
                c"encoder_pair".as_ptr(),
                inputs,
                outputs,
                CString::new(SOURCE).unwrap().as_ptr(),
                c"".as_ptr(),
                true,
                false,
            );
            mlx_vector_string_free(inputs);
            mlx_vector_string_free(outputs);
            Self(kernel)
        }
    }
}
thread_local! { static KERNEL: Kernel = Kernel::new(); }
pub(crate) fn project(x: &A, w: &A) -> Result<A> {
    ensure!(
        w.ndim() == 2
            && x.ndim() == 3
            && x.dim(0) == 1
            && matches!(x.dim(1), 1 | 2)
            && x.dim(2) == w.dim(1)
            && w.dim(1) % 128 == 0
            && w.dtype() == D::Float16
            && x.dtype() == D::Float32,
        "invalid paired projection"
    );
    let shape = [1, x.dim(1), w.dim(0)];
    unsafe {
        let stream = mlx_default_gpu_stream_new();
        let config = mlx_fast_metal_kernel_config_new();
        mlx_fast_metal_kernel_config_set_grid(config, shape[2] * 32, 1, 1);
        mlx_fast_metal_kernel_config_set_thread_group(config, 256, 1, 1);
        mlx_fast_metal_kernel_config_add_output_arg(config, shape.as_ptr(), 3, D::Float32.into());
        let inputs = mlx_vector_array_new();
        for a in [x, w] {
            mlx_vector_array_append_value(inputs, a.as_ptr());
        }
        let mut outputs = mlx_vector_array_new();
        let status = KERNEL.with(|kernel| {
            mlx_fast_metal_kernel_apply(&mut outputs, kernel.0, inputs, config, stream)
        });
        mlx_fast_metal_kernel_config_free(config);
        mlx_vector_array_free(inputs);
        mlx_stream_free(stream);
        let mut out = mlx_array_new();
        let ok = status == 0 && mlx_vector_array_get(&mut out, outputs, 0) == 0;
        mlx_vector_array_free(outputs);
        let out = A::from_ptr(out);
        ensure!(ok, "paired encoder projection failed");
        Ok(out)
    }
}

#[test]
#[ignore = "requires Metal"]
fn projection_parity() -> Result<()> {
    // Compare to an FP32 matmul with the same rounded weights. Cover a
    // one-frame yield query and two nonidentical Listener frames.
    for (width, rows) in [(1024, 3072), (4096, 1024)] {
        let weights = ops::arange::<_, f32>(0., (width * rows) as f32, None)?
            .sin()?
            .reshape(&[rows, width])?
            .as_dtype(D::Float16)?;
        for time in [1, 2] {
            let x = A::from_slice(
                &(0..time * width)
                    .map(|j| (j as f32 * 0.17).cos() * 0.01)
                    .collect::<Vec<_>>(),
                &[1, time, width],
            );
            let result = project(&x, &weights)?;
            let target = x.matmul(weights.as_dtype(D::Float32)?.transpose()?)?;
            let error = result.subtract(target)?.abs()?.max(false)?.item::<f32>();
            ensure!(error < 1e-4, "projection error {error}");
        }
    }
    Ok(())
}
