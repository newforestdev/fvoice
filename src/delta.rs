// Grouped-head DeltaNet for Amphion's 128-wide FP32 recurrent state.
// One SIMD group per state row, matching MLX's four reads per lane.
use crate::runtime::*;
use mlx_sys::*;
use std::ffi::CString;

const SOURCE: &str = r#"
    uint id = thread_position_in_grid.x;
    uint row = id / 32;
    uint head = row / 128;
    uint lane = id % 32;
    uint heads = prev_shape[0];
    uint groups = key_shape[1];
    uint group = head / (heads / groups);
    float s[4];
    for (uint i=0; i<4; ++i) s[i] = prev[id*4+i];
    // Keep state in registers across the prefill chunk. Round products
    // before additions as in the separate MLX FP32 reductions.
    for (uint t=0; t<uint(key_shape[0]); ++t) {
        uint offset = (t * groups + group) * 128 + lane * 4;
        uint h = t * heads + head;
        uint r = t * heads * 128 + row;
        float dot_k = 0;
        for (uint i=0; i<4; ++i) {
            s[i] *= float(decay[h]);
            volatile float product = s[i] * float(key[offset+i]);
            dot_k += product;
        }
        float delta = (float(value[r]) - metal::simd_sum(dot_k)) * float(beta[h]);
        float dot_q = 0;
        for (uint i=0; i<4; ++i) {
            volatile float update = delta * float(key[offset+i]);
            s[i] += update;
            volatile float product = s[i] * float(query[offset+i]);
            dot_q += product;
        }
        float result = metal::simd_sum(dot_q);
        if (lane == 0) readout[r] = result;
    }
    for (uint i=0; i<4; ++i) next_state[id*4+i] = s[i];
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
            let names = |list: &[&str]| {
                let v = mlx_vector_string_new();
                for s in list {
                    mlx_vector_string_append_value(v, CString::new(*s).unwrap().as_ptr());
                }
                v
            };
            let inputs = names(&["prev", "key", "query", "value", "decay", "beta"]);
            let outputs = names(&["next_state", "readout"]);
            let kernel = mlx_fast_metal_kernel_new(
                c"delta_decode".as_ptr(),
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
pub(crate) fn step(state: &A, k: &A, q: &A, v: &A, decay: &A, beta: &A) -> Result<(A, A)> {
    let h = state.dim(0);
    let (t, g) = (k.dim(0), k.dim(1));
    ensure!(
        state.shape() == [h, 128, 128]
            && g > 0
            && h % g == 0
            && t > 0
            && k.shape() == [t, g, 1, 128]
            && q.shape() == k.shape()
            && v.size() == (t * h * 128) as usize
            && decay.size() == (t * h) as usize
            && beta.size() == decay.size(),
        "invalid DeltaNet dimensions"
    );
    unsafe {
        let stream = mlx_default_gpu_stream_new();
        let config = mlx_fast_metal_kernel_config_new();
        mlx_fast_metal_kernel_config_set_grid(config, h * 128 * 32, 1, 1);
        mlx_fast_metal_kernel_config_set_thread_group(config, 256, 1, 1);
        for shape in [[h, 128, 128], [t, h, 128]] {
            mlx_fast_metal_kernel_config_add_output_arg(
                config,
                shape.as_ptr(),
                3,
                D::Float32.into(),
            );
        }
        let inputs = mlx_vector_array_new();
        for a in [state, k, q, v, decay, beta] {
            mlx_vector_array_append_value(inputs, a.as_ptr());
        }
        let mut outputs = mlx_vector_array_new();
        let status = KERNEL.with(|kernel| {
            mlx_fast_metal_kernel_apply(&mut outputs, kernel.0, inputs, config, stream)
        });
        mlx_fast_metal_kernel_config_free(config);
        mlx_vector_array_free(inputs);
        mlx_stream_free(stream);
        let result = (|| {
            ensure!(status == 0, "DeltaNet kernel failed");
            let get = |i| -> Result<A> {
                let mut a = mlx_array_new();
                let rc = mlx_vector_array_get(&mut a, outputs, i);
                let a = A::from_ptr(a);
                ensure!(rc == 0, "missing kernel output");
                Ok(a)
            };
            Ok((get(0)?, get(1)?))
        })();
        mlx_vector_array_free(outputs);
        result
    }
}

#[test]
#[ignore = "requires Metal"]
fn parity() -> Result<()> {
    let data = |len: usize| {
        A::from_slice(
            &(0..len)
                .map(|i| ((i * 137 % 193) as f32 - 96.) / 1024.)
                .collect::<Vec<_>>(),
            &[len as i32],
        )
    };
    let mut state = data(32 * 128 * 128).reshape(&[32, 128, 128])?;
    let k = data(32 * 128).reshape(&[32, 1, 128])?;
    let q = k.multiply(array!(0.09f32))?;
    let v = data(32 * 128).reshape(&[32, 128, 1])?;
    let b = data(32)
        .reshape(&[32, 1, 1])?
        .add(array!(0.5f32))?
        .as_dtype(D::Bfloat16)?;
    let g = data(32).reshape(&[32, 1, 1])?.add(array!(0.9f32))?;
    let mut actual = state.clone();
    for _ in 0..32 {
        state = state.multiply(&g)?;
        let err = v
            .subtract(state.multiply(&k)?.sum_axis(-1, true)?)?
            .multiply(&b)?;
        state = state.add(err.multiply(&k)?)?;
        let expected = state.multiply(&q)?.sum_axis(-1, false)?;
        let (next, out) = step(
            &actual,
            &k.reshape(&[1, 32, 1, 128])?,
            &q.reshape(&[1, 32, 1, 128])?,
            &v,
            &g,
            &b,
        )?;
        actual = next;
        for (x, y) in [(&state, &actual), (&expected, &out)] {
            x.eval()?;
            y.eval()?;
            let diff = x
                .as_slice::<f32>()
                .iter()
                .zip(y.as_slice::<f32>())
                .map(|(a, b)| (a - b).abs())
                .fold(0f32, f32::max);
            assert!(diff == 0., "max error {diff}");
        }
    }
    Ok(())
}
