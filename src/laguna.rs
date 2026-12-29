//! Laguna XS 2.1 (33B MoE, 3B active): hybrid sliding/global gated attention +
//! 256-expert top-8 sigmoid MoE, built on Inferrax's modular Metal OpsTape.
//!
//! Supports MLX affine 4-bit g64 checkpoints (`quantization` mixed 4/8-bit router
//! gates), FP16 KV caches (sliding ring + growable global), greedy decode via
//! OpsTape, and single-command-buffer prefill chunks.

use crate::checkpoint::{Checkpoint, KvCacheMode};
use crate::linear::{BufferSnapshot, Linear, NativeProjection};
use crate::ops::{
    OpsAttnParams, OpsBuffer, OpsLagunaKvParams, OpsMoeBucket, OpsMoeParams, OpsMoePlanePtr,
    OpsPostPreNormXhParams, OpsRouteParams, OpsTape,
};
use serde_json::Value;
use std::ffi::c_void;
use std::rc::Rc;

const PREFILL_CHUNK: usize = 128;
const MAX_VERIFY_ROWS: usize = 16;
const MAX_CAPTURE_LAYERS: usize = 8;
const DFLASH_CAPTURE_TAIL: usize = 2048;
// Scale routed MoE intermediate activations down before storing them in FP16
// (`mid`); the down projection is linear, so its slot output is scaled back up.
// Expert 161 in layer 38 produces SwiGLU activations > 6e5 on BOS token 0.
const MOE_MID_SCALE: f32 = 1.0 / 512.0;

#[derive(Clone, Debug)]
pub(crate) struct LagunaConfig {
    pub(crate) hidden: usize,
    pub(crate) inter: usize,
    pub(crate) num_layers: usize,
    pub(crate) nk: usize,
    pub(crate) hd: usize,
    pub(crate) vocab: usize,
    pub(crate) max_pos: usize,
    pub(crate) eps: f32,
    pub(crate) sliding_window: usize,
    pub(crate) layer_nq: Vec<usize>,
    pub(crate) layer_is_sliding: Vec<bool>,
    pub(crate) layer_is_moe: Vec<bool>,
    pub(crate) n_experts: usize,
    pub(crate) top_k: usize,
    pub(crate) moe_inter: usize,
    pub(crate) shared_inter: usize,
    pub(crate) routed_scale: f32,
    pub(crate) prefix: String,
    pub(crate) embed_name: String,
    pub(crate) head_name: String,
}

fn req_usize(cfg: &Value, key: &str) -> Result<usize, String> {
    cfg.get(key)
        .and_then(Value::as_u64)
        .and_then(|n| usize::try_from(n).ok())
        .filter(|&n| n > 0)
        .ok_or_else(|| format!("laguna config missing or invalid {key}"))
}

impl LagunaConfig {
    fn from_checkpoint(c: &Checkpoint) -> Result<Self, String> {
        let cfg = c.text();
        let hidden = req_usize(cfg, "hidden_size")?;
        let inter = req_usize(cfg, "intermediate_size")?;
        let num_layers = req_usize(cfg, "num_hidden_layers")?;
        let nk = req_usize(cfg, "num_key_value_heads")?;
        let hd = req_usize(cfg, "head_dim")?;
        let vocab = req_usize(cfg, "vocab_size")?;
        let max_pos = cfg
            .get("max_position_embeddings")
            .and_then(Value::as_u64)
            .and_then(|n| usize::try_from(n).ok())
            .filter(|&n| n > 0)
            .unwrap_or(262_144);
        let eps = cfg.get("rms_norm_eps").and_then(Value::as_f64).unwrap_or(1e-6) as f32;
        let sliding_window = cfg
            .get("sliding_window")
            .and_then(Value::as_u64)
            .and_then(|n| usize::try_from(n).ok())
            .filter(|&n| n > 0)
            .unwrap_or(512);
        let n_experts = req_usize(cfg, "num_experts")?;
        let top_k = req_usize(cfg, "num_experts_per_tok")?;
        let moe_inter = req_usize(cfg, "moe_intermediate_size")?;
        let shared_inter = req_usize(cfg, "shared_expert_intermediate_size")?;
        let routed_scale = cfg
            .get("moe_routed_scaling_factor")
            .and_then(Value::as_f64)
            .unwrap_or(1.0) as f32;
        let default_nq = req_usize(cfg, "num_attention_heads")?;
        let stride = cfg
            .get("decoder_sparse_step")
            .and_then(Value::as_u64)
            .and_then(|n| usize::try_from(n).ok())
            .unwrap_or(1)
            .max(1);
        let layer_nq = match cfg.get("num_attention_heads_per_layer").and_then(Value::as_array) {
            Some(arr) => {
                if arr.len() != num_layers {
                    return Err(format!(
                        "laguna num_attention_heads_per_layer len {} != {num_layers}",
                        arr.len()
                    ));
                }
                arr.iter()
                    .map(|v| {
                        v.as_u64()
                            .and_then(|n| usize::try_from(n).ok())
                            .filter(|&n| n > 0 && n.is_multiple_of(nk))
                            .ok_or_else(|| "laguna invalid per-layer head count".to_owned())
                    })
                    .collect::<Result<Vec<_>, _>>()?
            }
            None => vec![default_nq; num_layers],
        };
        let layer_is_sliding = match cfg.get("layer_types").and_then(Value::as_array) {
            Some(arr) => {
                if arr.len() != num_layers {
                    return Err(format!("laguna layer_types len {} != {num_layers}", arr.len()));
                }
                arr.iter()
                    .map(|v| match v.as_str() {
                        Some("sliding_attention") => Ok(true),
                        Some("full_attention") => Ok(false),
                        other => Err(format!("laguna unsupported layer_type: {other:?}")),
                    })
                    .collect::<Result<Vec<_>, _>>()?
            }
            None => vec![false; num_layers],
        };
        let mlp_only: Vec<usize> = cfg
            .get("mlp_only_layers")
            .and_then(Value::as_array)
            .map(|a| {
                a.iter()
                    .filter_map(|v| v.as_u64().and_then(|n| usize::try_from(n).ok()))
                    .collect()
            })
            .unwrap_or_default();
        let layer_is_moe = (0..num_layers)
            .map(|i| n_experts > 0 && (i + 1).is_multiple_of(stride) && !mlp_only.contains(&i))
            .collect();
        if hidden != 2048 && hidden % 4 != 0 {
            return Err(format!("laguna unsupported hidden_size {hidden}"));
        }
        if hd == 0 || hd > 256 || hd % 2 != 0 {
            return Err(format!("laguna unsupported head_dim {hd}"));
        }
        let prefix = if c.has("language_model.model.embed_tokens.weight") {
            "language_model.model".to_owned()
        } else if c.has("model.language_model.embed_tokens.weight") {
            "model.language_model".to_owned()
        } else {
            "model".to_owned()
        };
        let head_name = if c.has("language_model.lm_head.weight") {
            "language_model.lm_head".to_owned()
        } else {
            "lm_head".to_owned()
        };
        let embed_name = format!("{prefix}.embed_tokens");
        Ok(Self {
            hidden,
            inter,
            num_layers,
            nk,
            hd,
            vocab,
            max_pos,
            eps,
            sliding_window,
            layer_nq,
            layer_is_sliding,
            layer_is_moe,
            n_experts,
            top_k,
            moe_inter,
            shared_inter,
            routed_scale,
            prefix,
            embed_name,
            head_name,
        })
    }
}

fn upload_f32(gpu: &Linear, vals: &[f32]) -> Result<OpsBuffer, String> {
    let mut buf = OpsBuffer::new(gpu, (vals.len() * 4).max(16), true)?;
    buf.as_mut_slice::<f32>(vals.len()).copy_from_slice(vals);
    Ok(buf)
}

fn upload_tensor(c: &Checkpoint, gpu: &Linear, name: &str) -> Result<OpsBuffer, String> {
    let vals = c.values(name)?;
    upload_f32(gpu, &vals)
}

fn rope_inv_freq(head_dim: usize, partial: f32, base: f32, yarn: Option<(f32, f32, f32)>) -> Vec<f32> {
    let dim = ((head_dim as f32) * partial).round() as usize;
    let half = (dim / 2).max(1);
    let mut inv: Vec<f32> = (0..half)
        .map(|i| 1.0 / base.powf((2 * i) as f32 / dim as f32))
        .collect();
    if let Some((factor, orig_max, beta_fast)) = yarn {
        let beta_slow = 1.0f32;
        let find = |rot: f32| -> f32 {
            (dim as f32 * (orig_max / (rot * 2.0 * std::f32::consts::PI)).ln())
                / (2.0 * base.ln())
        };
        let low = find(beta_fast).floor().clamp(0.0, (dim - 1) as f32);
        let high = find(beta_slow).ceil().clamp(0.0, (dim - 1) as f32);
        let span = if (high - low).abs() < 1e-6 { 1e-3 } else { high - low };
        for (i, v) in inv.iter_mut().enumerate() {
            let ramp = ((i as f32 - low) / span).clamp(0.0, 1.0);
            let mask = 1.0 - ramp;
            *v *= mask + (1.0 - mask) / factor;
        }
    }
    inv
}

struct KvCache {
    is_sliding: bool,
    cap: usize,
    nk: usize,
    hd: usize,
    k: OpsBuffer,
    v: OpsBuffer,
}

impl KvCache {
    fn new(gpu: &Linear, nk: usize, hd: usize, sliding: usize) -> Result<Self, String> {
        let is_sliding = sliding > 0;
        let cap = if is_sliding {
            (sliding + PREFILL_CHUNK).next_power_of_two()
        } else {
            256
        };
        let bytes = cap * nk * hd * 2;
        Ok(Self {
            is_sliding,
            cap,
            nk,
            hd,
            k: OpsBuffer::new(gpu, bytes, false)?,
            v: OpsBuffer::new(gpu, bytes, false)?,
        })
    }

    fn ensure_cap(&mut self, gpu: &Linear, need_pos: usize, used_pos: usize) -> Result<(), String> {
        if self.is_sliding || need_pos <= self.cap {
            return Ok(());
        }
        let mut new_cap = self.cap.max(256);
        while new_cap < need_pos {
            new_cap *= 2;
        }
        let bytes = new_cap * self.nk * self.hd * 2;
        let new_k = OpsBuffer::new(gpu, bytes, false)?;
        let new_v = OpsBuffer::new(gpu, bytes, false)?;
        let copy = used_pos * self.nk * self.hd * 2;
        if copy > 0 {
            let mut tape = OpsTape::default();
            tape.copy_buf(self.k.as_buf(), new_k.as_buf(), copy);
            tape.copy_buf(self.v.as_buf(), new_v.as_buf(), copy);
            tape.execute(gpu, &[])?;
        }
        self.k = new_k;
        self.v = new_v;
        self.cap = new_cap;
        Ok(())
    }
}

struct Scratch {
    cap: usize,
    x_cur: OpsBuffer,
    x_norm: OpsBuffer,
    x_h: OpsBuffer,
    x_sum: OpsBuffer,
    q: OpsBuffer,
    k: OpsBuffer,
    v: OpsBuffer,
    g: OpsBuffer,
    attn_out: OpsBuffer,
    attn_proj: OpsBuffer,
    mlp_gate: OpsBuffer,
    mlp_up: OpsBuffer,
    mlp_out: OpsBuffer,
    shared_gate: OpsBuffer,
    shared_up: OpsBuffer,
    shared_out: OpsBuffer,
    shared_h: OpsBuffer,
    shared_sum: OpsBuffer,
    dense_h: OpsBuffer,
    dense_sum: OpsBuffer,
    moe_out: OpsBuffer,
    route_logits: OpsBuffer,
    top_ids: OpsBuffer,
    top_wts: OpsBuffer,
    moe_mid: OpsBuffer,
    moe_slot_out: OpsBuffer,
    moe_sorted: OpsBuffer,
    moe_buckets: OpsBuffer,
    moe_bucket_meta: OpsBuffer,
    part_ml: OpsBuffer,
    part_o: OpsBuffer,
    head_in: OpsBuffer,
    logits: OpsBuffer,
    win_ids: OpsBuffer,
    win_vals: OpsBuffer,
    taps: OpsBuffer,
}

impl Scratch {
    fn new(gpu: &Linear, cfg: &LagunaConfig) -> Result<Self, String> {
        let cap = PREFILL_CHUNK;
        let h = cfg.hidden;
        let max_nq = cfg.layer_nq.iter().copied().max().unwrap_or(1);
        let q_dim = max_nq * cfg.hd;
        let kv_dim = cfg.nk * cfg.hd;
        let inter = cfg.inter.max(cfg.moe_inter).max(cfg.shared_inter);
        let max_dim = q_dim.max(h).max(inter).max(2 * h);
        let top_k = cfg.top_k;
        let n_experts = cfg.n_experts;
        let slots = cap * top_k;
        let mut logits = OpsBuffer::new(gpu, cfg.vocab * 4, true)?;
        let _ = &mut logits;
        Ok(Self {
            cap,
            x_cur: OpsBuffer::new(gpu, cap * h * 4, true)?,
            x_norm: OpsBuffer::new(gpu, cap * h * 4, false)?,
            x_h: OpsBuffer::new(gpu, cap.max(16) * max_dim * 2, false)?,
            x_sum: OpsBuffer::new(gpu, cap.max(16) * (max_dim / 64).max(1) * 4, false)?,
            q: OpsBuffer::new(gpu, cap * q_dim * 4, false)?,
            k: OpsBuffer::new(gpu, cap * kv_dim * 4, false)?,
            v: OpsBuffer::new(gpu, cap * kv_dim * 4, false)?,
            g: OpsBuffer::new(gpu, cap * max_nq.max(1) * 4, false)?,
            attn_out: OpsBuffer::new(gpu, cap * q_dim * 4, false)?,
            attn_proj: OpsBuffer::new(gpu, cap * h * 4, false)?,
            mlp_gate: OpsBuffer::new(gpu, cap * inter * 4, false)?,
            mlp_up: OpsBuffer::new(gpu, cap * inter * 4, false)?,
            mlp_out: OpsBuffer::new(gpu, cap * h * 4, false)?,
            shared_gate: OpsBuffer::new(gpu, cap * cfg.shared_inter.max(1) * 4, false)?,
            shared_up: OpsBuffer::new(gpu, cap * cfg.shared_inter.max(1) * 4, false)?,
            shared_out: OpsBuffer::new(gpu, cap * h * 4, false)?,
            shared_h: OpsBuffer::new(gpu, cap * cfg.shared_inter.max(1) * 2, false)?,
            shared_sum: OpsBuffer::new(gpu, cap * (cfg.shared_inter.max(64) / 64) * 4, false)?,
            dense_h: OpsBuffer::new(gpu, cap * cfg.inter.max(1) * 2, false)?,
            dense_sum: OpsBuffer::new(gpu, cap * (cfg.inter.max(64) / 64) * 4, false)?,
            moe_out: OpsBuffer::new(gpu, cap * h * 4, false)?,
            route_logits: OpsBuffer::new(gpu, cap * n_experts * 4, false)?,
            top_ids: OpsBuffer::new(gpu, slots * 4, true)?,
            top_wts: OpsBuffer::new(gpu, slots * 4, true)?,
            moe_mid: OpsBuffer::new(gpu, slots * cfg.moe_inter * 2, false)?,
            moe_slot_out: OpsBuffer::new(gpu, slots * h * 4, false)?,
            moe_sorted: OpsBuffer::new(gpu, slots * 8, true)?,
            moe_buckets: OpsBuffer::new(gpu, slots * std::mem::size_of::<OpsMoeBucket>(), true)?,
            moe_bucket_meta: OpsBuffer::new(gpu, 16, true)?,
            part_ml: OpsBuffer::new(gpu, 16 * max_nq * 64 * 8, false)?,
            part_o: OpsBuffer::new(gpu, 16 * max_nq * 64 * cfg.hd * 4, false)?,
            head_in: OpsBuffer::new(gpu, h * 4, false)?,
            logits,
            win_ids: OpsBuffer::new(gpu, MAX_VERIFY_ROWS * ((cfg.vocab + 511) / 512) * 4, true)?,
            win_vals: OpsBuffer::new(gpu, MAX_VERIFY_ROWS * ((cfg.vocab + 511) / 512) * 4, true)?,
            taps: OpsBuffer::new(gpu, cap * MAX_CAPTURE_LAYERS * h * 4, true)?,
        })
    }
}

struct LagunaLayer {
    nq: usize,
    is_sliding: bool,
    is_moe: bool,
    input_norm: OpsBuffer,
    post_norm: OpsBuffer,
    q_norm: OpsBuffer,
    k_norm: OpsBuffer,
    q_proj: NativeProjection,
    k_proj: NativeProjection,
    v_proj: NativeProjection,
    o_proj: NativeProjection,
    g_proj: NativeProjection,
    gate_proj: Option<NativeProjection>,
    up_proj: Option<NativeProjection>,
    down_proj: Option<NativeProjection>,
    router_proj: Option<NativeProjection>,
    router_bias: Option<OpsBuffer>,
    shared_gate: Option<NativeProjection>,
    shared_up: Option<NativeProjection>,
    shared_down: Option<NativeProjection>,
}

pub(crate) struct Laguna {
    cfg: LagunaConfig,
    layers: Vec<LagunaLayer>,
    kv: Vec<KvCache>,
    final_norm: OpsBuffer,
    head: NativeProjection,
    inv_freq_full: OpsBuffer,
    inv_freq_slide: OpsBuffer,
    rotary_full: usize,
    rotary_slide: usize,
    scratch: Scratch,
    tape: OpsTape,
    experts: Rc<LagunaExperts>,
    emb_scratch: Vec<f32>,
    limit: usize,
    use_nax: bool,
}

fn build_expert_planes(
    c: &Checkpoint,
    gpu: &Linear,
    base: &str,
    n_experts: usize,
) -> Result<(OpsBuffer, u64), String> {
    let pb = c.expert_plane_bytes(base)? as usize;
    let total = pb
        .checked_mul(n_experts)
        .ok_or_else(|| format!("{base}: expert plane total overflow"))?;
    let mut buf = OpsBuffer::new(gpu, total, true)?;
    {
        let dst = buf.as_mut_slice::<u8>(total);
        for e in 0..n_experts {
            let m = c.projection_matrix(base, Some(e))?;
            let a = m.affine.ok_or_else(|| format!("{base}: expected affine expert plane"))?;
            let mut off = e * pb;
            dst[off..off + m.data.len()].copy_from_slice(m.data);
            off += m.data.len();
            dst[off..off + a.scales.len()].copy_from_slice(a.scales);
            off += a.scales.len();
            dst[off..off + a.biases.len()].copy_from_slice(a.biases);
            off += a.biases.len();
            if off != (e + 1) * pb {
                return Err(format!("{base}: expert plane size mismatch"));
            }
        }
    }
    let base_addr = buf.gpu_address();
    Ok((buf, base_addr))
}

#[derive(Clone, Copy)]
enum ChunkMode {
    Advance,
    EmitLast { need_logits: bool, emit_greedy: bool },
    VerifyAll,
}

struct LagunaExperts {
    planes: Vec<Option<OpsBuffer>>,
    _bufs: Vec<OpsBuffer>,
    slab_handles: Vec<*mut c_void>,
}

fn build_laguna_experts(c: &Checkpoint, cfg: &LagunaConfig) -> Result<LagunaExperts, String> {
    let gpu = c.gpu()?;
    let mut planes = Vec::with_capacity(cfg.num_layers);
    let mut bufs = Vec::with_capacity(cfg.num_layers * 3);
    let mut slab_handles = Vec::with_capacity(cfg.num_layers * 3);
    for i in 0..cfg.num_layers {
        if !cfg.layer_is_moe[i] {
            planes.push(None);
            continue;
        }
        let lp = format!("{}.layers.{i}", cfg.prefix);
        let mut ptrs = vec![OpsMoePlanePtr::default(); cfg.n_experts];
        for (j, name) in [
            format!("{lp}.mlp.switch_mlp.gate_proj"),
            format!("{lp}.mlp.switch_mlp.up_proj"),
            format!("{lp}.mlp.switch_mlp.down_proj"),
        ]
        .iter()
        .enumerate()
        {
            let (buf, base_addr) = build_expert_planes(c, gpu, name, cfg.n_experts)?;
            let pb = c.expert_plane_bytes(name)? as u64;
            for e in 0..cfg.n_experts {
                let a = base_addr + e as u64 * pb;
                match j {
                    0 => ptrs[e].gate_addr = a,
                    1 => ptrs[e].up_addr = a,
                    _ => ptrs[e].down_addr = a,
                }
            }
            slab_handles.push(buf.raw());
            bufs.push(buf);
        }
        for p in ptrs.iter_mut() {
            p.gate_scale2 = 1.0;
            p.up_scale2 = 1.0;
            p.down_scale2 = 1.0;
        }
        let mut planes_buf = OpsBuffer::new(
            gpu,
            cfg.n_experts * std::mem::size_of::<OpsMoePlanePtr>(),
            true,
        )?;
        planes_buf
            .as_mut_slice::<OpsMoePlanePtr>(cfg.n_experts)
            .copy_from_slice(&ptrs);
        planes.push(Some(planes_buf));
    }
    Ok(LagunaExperts { planes, _bufs: bufs, slab_handles })
}

/// Rewind snapshot for Laguna prefix caching. Full-attention KV caches are
/// position-indexed, so slots at positions <= `pos` are never mutated by later
/// decode and need no copy. Sliding-window ring caches wrap and are copied.
pub(crate) struct LagunaPromptSnap {
    pub(crate) pos: usize,
    sliding_caps: Vec<usize>,
    bufs: Option<BufferSnapshot>,
}

impl Laguna {
    pub(crate) fn new(c: &Checkpoint) -> Result<Self, String> {
        let cfg = LagunaConfig::from_checkpoint(c)?;
        let gpu = c.gpu()?;
        if c.kv_cache() != KvCacheMode::Fp16 {
            // FP16 KV only for now (INT8 would need separate Laguna attention kernels).
            return Err("laguna: only --kv-cache fp16 is currently supported".into());
        }
        let rotary_slide = cfg.hd;
        let final_norm = upload_tensor(c, gpu, &format!("{}.norm.weight", cfg.prefix))?;
        let head = c.native_projection(&cfg.head_name)?;
        if !head.is_packed() {
            return Err(format!("laguna: {} requires GPU shared cache budget", cfg.head_name));
        }
        // RoPE tables: full-attention YaRN partial 0.5; sliding default partial 1.0.
        let full_dim = (cfg.hd as f32 * 0.5).round() as usize;
        let inv_freq_full = upload_f32(
            gpu,
            &rope_inv_freq(cfg.hd, 0.5, 500_000.0, Some((32.0, 8192.0, 64.0))),
        )?;
        let inv_freq_slide = upload_f32(gpu, &rope_inv_freq(cfg.hd, 1.0, 10_000.0, None))?;

        let experts = c.get_or_init_resident_mtp("laguna.experts.v1", || {
            build_laguna_experts(c, &cfg)
        })?;
        let mut layers = Vec::with_capacity(cfg.num_layers);
        for i in 0..cfg.num_layers {
            let lp = format!("{}.layers.{i}", cfg.prefix);
            let ap = format!("{lp}.self_attn");
            let nq = cfg.layer_nq[i];
            let is_sliding = cfg.layer_is_sliding[i];
            let is_moe = cfg.layer_is_moe[i];
            let input_norm = upload_tensor(c, gpu, &format!("{lp}.input_layernorm.weight"))?;
            let post_norm = upload_tensor(c, gpu, &format!("{lp}.post_attention_layernorm.weight"))?;
            let q_norm = upload_tensor(c, gpu, &format!("{ap}.q_norm.weight"))?;
            let k_norm = upload_tensor(c, gpu, &format!("{ap}.k_norm.weight"))?;
            let q_proj = c.native_projection(&format!("{ap}.q_proj"))?;
            let k_proj = c.native_projection(&format!("{ap}.k_proj"))?;
            let v_proj = c.native_projection(&format!("{ap}.v_proj"))?;
            let o_proj = c.native_projection(&format!("{ap}.o_proj"))?;
            let g_proj = c.native_projection(&format!("{ap}.g_proj"))?;
            type OptProj = Option<NativeProjection>;
            type OptBuf = Option<OpsBuffer>;
            let (
                dense_gate,
                dense_up,
                dense_down,
                router_proj,
                router_bias,
                shared_gate,
                shared_up,
                shared_down,
            ): (OptProj, OptProj, OptProj, OptProj, OptBuf, OptProj, OptProj, OptProj) = if is_moe {
                let sg = c.native_projection(&format!("{lp}.mlp.shared_expert.gate_proj"))?;
                let su = c.native_projection(&format!("{lp}.mlp.shared_expert.up_proj"))?;
                let sd = c.native_projection(&format!("{lp}.mlp.shared_expert.down_proj"))?;
                let router = c.native_projection(&format!("{lp}.mlp.gate.proj"))?;
                let rb = upload_tensor(c, gpu, &format!("{lp}.mlp.gate.e_score_correction_bias"))?;
                (
                    None,
                    None,
                    None,
                    Some(router),
                    Some(rb),
                    Some(sg),
                    Some(su),
                    Some(sd),
                )
            } else {
                (
                    Some(c.native_projection(&format!("{lp}.mlp.gate_proj"))?),
                    Some(c.native_projection(&format!("{lp}.mlp.up_proj"))?),
                    Some(c.native_projection(&format!("{lp}.mlp.down_proj"))?),
                    None,
                    None,
                    None,
                    None,
                    None,
                )
            };
            if !q_proj.is_packed() || !k_proj.is_packed() || !v_proj.is_packed() || !o_proj.is_packed() || !g_proj.is_packed() {
                return Err(format!("laguna: layer {i} attention projections require GPU cache budget"));
            }
            if let Some(p) = &router_proj {
                if !p.is_packed() {
                    return Err(format!("laguna: layer {i} router requires GPU cache budget"));
                }
            }
            layers.push(LagunaLayer {
                nq,
                is_sliding,
                is_moe,
                input_norm,
                post_norm,
                q_norm,
                k_norm,
                q_proj,
                k_proj,
                v_proj,
                o_proj,
                g_proj,
                gate_proj: dense_gate,
                up_proj: dense_up,
                down_proj: dense_down,
                router_proj,
                router_bias,
                shared_gate,
                shared_up,
                shared_down,
            });
        }
        let mut kv = Vec::with_capacity(cfg.num_layers);
        for i in 0..cfg.num_layers {
            let sliding = if cfg.layer_is_sliding[i] { cfg.sliding_window } else { 0 };
            kv.push(KvCache::new(gpu, cfg.nk, cfg.hd, sliding)?);
        }
        let scratch = Scratch::new(gpu, &cfg)?;
        let use_nax = OpsTape::has_native_nax(gpu);
        Ok(Self {
            limit: cfg.max_pos,
            cfg,
            layers,
            kv,
            final_norm,
            head,
            inv_freq_full,
            inv_freq_slide,
            rotary_full: full_dim,
            rotary_slide,
            scratch,
            tape: OpsTape::default(),
            experts,
            emb_scratch: Vec::new(),
            use_nax,
        })
    }

    pub(crate) fn vocab_size(&self) -> usize { self.cfg.vocab }
    pub(crate) fn context_limit(&self) -> usize { self.limit }
    pub(crate) fn set_context_limit(&mut self, limit: usize) { self.limit = limit.min(self.cfg.max_pos); }

    pub(crate) fn snapshot_prompt(&self, c: &Checkpoint, pos: usize) -> Option<LagunaPromptSnap> {
        let gpu = c.gpu().ok()?;
        let mut sliding_caps = Vec::new();
        let mut ptrs = Vec::new();
        for kv in &self.kv {
            if kv.is_sliding {
                sliding_caps.push(kv.cap);
                ptrs.push(kv.k.raw());
                ptrs.push(kv.v.raw());
            }
        }
        let bufs = if ptrs.is_empty() {
            None
        } else {
            Some(gpu.clone_buffers(&ptrs)?)
        };
        Some(LagunaPromptSnap { pos, sliding_caps, bufs })
    }

    pub(crate) fn restore_prompt_snapshot(&mut self, c: &Checkpoint, snap: &LagunaPromptSnap) -> bool {
        let Ok(gpu) = c.gpu() else { return false };
        let mut ptrs = Vec::new();
        let mut n = 0usize;
        for kv in &self.kv {
            if kv.is_sliding {
                if snap.sliding_caps.get(n).copied() != Some(kv.cap) {
                    return false;
                }
                n += 1;
                ptrs.push(kv.k.raw());
                ptrs.push(kv.v.raw());
            }
        }
        if n != snap.sliding_caps.len() {
            return false;
        }
        match &snap.bufs {
            Some(bufs) => gpu.restore_buffers(bufs, &ptrs),
            None => ptrs.is_empty(),
        }
    }

    pub(crate) fn clone_live(&mut self, c: &Checkpoint, pos: usize) -> Option<Self> {
        if pos == 0 {
            return None;
        }
        let gpu = c.gpu().ok()?;
        let mut cloned = Self::new(c).ok()?;
        cloned.limit = self.limit;
        for (dst, src) in cloned.kv.iter_mut().zip(&self.kv) {
            if dst.cap < src.cap {
                dst.ensure_cap(gpu, src.cap, 0).ok()?;
            }
            if dst.cap != src.cap {
                return None;
            }
        }
        let mut src_ptrs = Vec::with_capacity(self.kv.len() * 2);
        let mut dst_ptrs = Vec::with_capacity(self.kv.len() * 2);
        for kv in &self.kv {
            src_ptrs.push(kv.k.raw());
            src_ptrs.push(kv.v.raw());
        }
        for kv in &cloned.kv {
            dst_ptrs.push(kv.k.raw());
            dst_ptrs.push(kv.v.raw());
        }
        let bufs = gpu.clone_buffers(&src_ptrs)?;
        if !gpu.restore_buffers(&bufs, &dst_ptrs) {
            return None;
        }
        Some(cloned)
    }

    fn attn_params(&self, layer: &LagunaLayer, cache: &KvCache, count: usize, base_pos: usize) -> OpsAttnParams {
        OpsAttnParams {
            count: count as u32,
            base_pos: base_pos as u32,
            nq: layer.nq as u32,
            nk: self.cfg.nk as u32,
            head_dim: self.cfg.hd as u32,
            kv_cap: cache.cap as u32,
            sliding: if layer.is_sliding { self.cfg.sliding_window as u32 } else { 0 },
            d_rel: 0,
            rel_extent: 0,
            has_sink: 0,
            has_gate: 0,
            kv_int8: 0,
            scale: 1.0 / (self.cfg.hd as f32).sqrt(),
            splits: 64,
            k_clip_thresh: 0.0,
            v_norm_eps: 0.0,
        }
    }

    pub(crate) fn forward_tokens(
        &mut self,
        c: &Checkpoint,
        tokens: &[u32],
        start_pos: usize,
        need_logits: bool,
        emit_greedy: bool,
    ) -> Result<(Vec<f32>, Option<u32>), String> {
        let (logits, winners, _) =
            self.forward_tokens_capturing(c, tokens, start_pos, need_logits, emit_greedy, None)?;
        Ok((logits, winners.first().copied()))
    }

    pub(crate) fn forward_tokens_capturing(
        &mut self,
        c: &Checkpoint,
        tokens: &[u32],
        start_pos: usize,
        need_logits: bool,
        emit_greedy: bool,
        capture_layers: Option<&[usize]>,
    ) -> Result<(Vec<f32>, Vec<u32>, Vec<Vec<f32>>), String> {
        if tokens.is_empty() {
            return Err("empty laguna token slice".into());
        }
        if start_pos + tokens.len() > self.limit {
            return Err(format!(
                "laguna context length {} exceeds limit {}",
                start_pos + tokens.len(),
                self.limit
            ));
        }
        let gpu = c.gpu()?;
        let total = tokens.len();
        if let Some(tok) = tokens.iter().find(|&&t| t as usize >= self.cfg.vocab) {
            return Err(format!("token {tok} outside vocab {}", self.cfg.vocab));
        }
        self.ensure_kv_for(gpu, start_pos + total, start_pos)?;
        let capture_layers = capture_layers.filter(|cl| !cl.is_empty());
        let cap_start = if capture_layers.is_some() {
            total.saturating_sub(DFLASH_CAPTURE_TAIL)
        } else {
            total
        };
        let mut all_captured = Vec::new();
        let mut last_logits = Vec::new();
        let mut last_winners = Vec::new();
        let mut offset = 0usize;
        while offset < total {
            let count = (total - offset).min(PREFILL_CHUNK);
            let is_last = offset + count == total;
            let chunk = &tokens[offset..offset + count];
            let chunk_pos = start_pos + offset;
            let mode = if is_last && need_logits {
                ChunkMode::EmitLast { need_logits: true, emit_greedy }
            } else if is_last && emit_greedy {
                ChunkMode::EmitLast { need_logits: false, emit_greedy: true }
            } else {
                ChunkMode::Advance
            };
            let (cap_arg, cap_skip) = match capture_layers {
                Some(cl) if offset + count > cap_start => {
                    (Some(cl), cap_start.saturating_sub(offset))
                }
                _ => (None, count),
            };
            let (logits, winners, mut captured) =
                self.run_chunk(c, gpu, chunk, chunk_pos, mode, cap_arg, cap_skip)?;
            if !captured.is_empty() {
                all_captured.append(&mut captured);
            }
            if is_last {
                last_logits = logits;
                last_winners = winners;
            }
            offset += count;
        }
        Ok((last_logits, last_winners, all_captured))
    }

    pub(crate) fn advance_tokens(
        &mut self,
        c: &Checkpoint,
        tokens: &[u32],
        start_pos: usize,
    ) -> Result<(), String> {
        let _ = self.forward_tokens(c, tokens, start_pos, false, false)?;
        Ok(())
    }

    pub(crate) fn can_verify(&self) -> bool { true }

    /// Linear speculative verification (`1..=16` tokens) with zero rollback replay:
    /// position-indexed KV slots beyond the accepted prefix are simply overwritten
    /// by subsequent writes (sliding ring capacity > window + verify window).
    pub(crate) fn verify_greedy_capturing(
        &mut self,
        c: &Checkpoint,
        tokens: &[u32],
        start_pos: usize,
        capture_layers: Option<&[usize]>,
    ) -> Result<(Vec<u32>, usize, Vec<Vec<f32>>), String> {
        if tokens.is_empty() || tokens.len() > MAX_VERIFY_ROWS {
            return Err(format!(
                "laguna verify window {} out of 1..={MAX_VERIFY_ROWS}",
                tokens.len()
            ));
        }
        if start_pos + tokens.len() > self.limit {
            return Err(format!(
                "laguna verify length {} exceeds limit {}",
                start_pos + tokens.len(),
                self.limit
            ));
        }
        let gpu = c.gpu()?;
        self.ensure_kv_for(gpu, start_pos + tokens.len(), start_pos)?;
        let capture_layers = capture_layers.filter(|cl| !cl.is_empty());
        let (_, mut ids, mut captured) = self.run_chunk(
            c,
            gpu,
            tokens,
            start_pos,
            ChunkMode::VerifyAll,
            capture_layers,
            0,
        )?;
        if ids.len() != tokens.len() {
            return Err("laguna verify row count mismatch".into());
        }
        let accepted = ids
            .iter()
            .zip(&tokens[1..])
            .take_while(|(a, b)| a == b)
            .count();
        let keep = accepted + 1;
        ids.truncate(keep);
        if capture_layers.is_some() {
            captured.truncate(keep);
        }
        Ok((ids, 0, captured))
    }

    fn ensure_kv_for(&mut self, gpu: &Linear, need_pos: usize, used_pos: usize) -> Result<(), String> {
        for (li, layer) in self.layers.iter().enumerate() {
            if !layer.is_sliding {
                self.kv[li].ensure_cap(gpu, need_pos, used_pos)?;
            }
        }
        Ok(())
    }

    fn run_chunk(
        &mut self,
        c: &Checkpoint,
        gpu: &Linear,
        tokens: &[u32],
        base_pos: usize,
        mode: ChunkMode,
        capture_layers: Option<&[usize]>,
        capture_skip: usize,
    ) -> Result<(Vec<f32>, Vec<u32>, Vec<Vec<f32>>), String> {
        let count = tokens.len();
        if count == 0 || count > self.scratch.cap {
            return Err("laguna invalid chunk size".into());
        }
        let h = self.cfg.hidden;
        let eps = self.cfg.eps;
        let want_logits = matches!(mode, ChunkMode::EmitLast { need_logits: true, .. });
        let want_greedy_last = matches!(mode, ChunkMode::EmitLast { emit_greedy: true, .. });
        let verify_all = matches!(mode, ChunkMode::VerifyAll);
        let n_taps = capture_layers.map_or(0, |cl| cl.len());
        if n_taps > MAX_CAPTURE_LAYERS {
            return Err(format!("laguna capture layers {n_taps} exceed max {MAX_CAPTURE_LAYERS}"));
        }
        let taps_buf = self.scratch.taps.as_buf();
        // Embed on CPU into the shared x_cur buffer.
        self.emb_scratch.clear();
        self.emb_scratch.reserve(count * h);
        for &tok in tokens {
            c.row_into(&self.cfg.embed_name, tok as usize, &mut self.emb_scratch)?;
        }
        if self.emb_scratch.len() != count * h {
            return Err("laguna embedding width mismatch".into());
        }
        self.scratch
            .x_cur
            .as_mut_slice::<f32>(count * h)
            .copy_from_slice(&self.emb_scratch);

        let mut tape = std::mem::take(&mut self.tape);
        tape.clear();
        let use_nax = self.use_nax;
        let x_cur = self.scratch.x_cur.as_buf();
        let x_norm = self.scratch.x_norm.as_buf();
        let x_h = self.scratch.x_h.as_buf();
        let x_sum = self.scratch.x_sum.as_buf();
        let q_buf = self.scratch.q.as_buf();
        let k_buf = self.scratch.k.as_buf();
        let v_buf = self.scratch.v.as_buf();
        let g_buf = self.scratch.g.as_buf();
        let attn_out = self.scratch.attn_out.as_buf();
        let attn_proj = self.scratch.attn_proj.as_buf();
        let mlp_gate = self.scratch.mlp_gate.as_buf();
        let mlp_up = self.scratch.mlp_up.as_buf();
        let mlp_out = self.scratch.mlp_out.as_buf();
        let shared_gate = self.scratch.shared_gate.as_buf();
        let shared_up = self.scratch.shared_up.as_buf();
        let shared_out = self.scratch.shared_out.as_buf();
        let shared_h = self.scratch.shared_h.as_buf();
        let shared_sum = self.scratch.shared_sum.as_buf();
        let dense_h = self.scratch.dense_h.as_buf();
        let dense_sum = self.scratch.dense_sum.as_buf();
        let moe_out = self.scratch.moe_out.as_buf();
        let route_logits = self.scratch.route_logits.as_buf();
        let top_ids = self.scratch.top_ids.as_buf();
        let top_wts = self.scratch.top_wts.as_buf();
        let moe_mid = self.scratch.moe_mid.as_buf();
        let moe_slot_out = self.scratch.moe_slot_out.as_buf();
        let moe_sorted = self.scratch.moe_sorted.as_buf();
        let moe_buckets = self.scratch.moe_buckets.as_buf();
        let moe_bucket_meta = self.scratch.moe_bucket_meta.as_buf();
        let part_ml = self.scratch.part_ml.as_buf();
        let part_o = self.scratch.part_o.as_buf();

        let mid_flags = 2u32 | 8u32 | 16u32 | 32u32 | 64u32; // resid_add | pre_norm | xh | xs | xnorm
        let next_flags = 2u32 | 8u32 | 16u32 | 32u32; // next attention only needs x_h/x_sum

        // Entry RMSNorm for layer 0 (x_cur -> x_norm + prepped x_h/x_sum).
        tape.post_pre_norm_xh(
            None,
            x_cur,
            None,
            Some(self.layers[0].input_norm.as_buf()),
            Some(x_h),
            Some(x_sum),
            Some(x_norm),
            None,
            OpsPostPreNormXhParams {
                count: count as u32,
                dim: h as u32,
                flags: 8 | 16 | 32,
                tap_stride: 0,
                tap_offset: 0,
                post_eps: eps,
                pre_eps: eps,
                pad0: 0,
            },
        );

        for li in 0..self.cfg.num_layers {
            let layer = &self.layers[li];
            let nq = layer.nq;
            let hd = self.cfg.hd;
            let is_sliding = layer.is_sliding;
            let is_moe = layer.is_moe;
            let post_norm = layer.post_norm.as_buf();
            let q_norm = layer.q_norm.as_buf();
            let k_norm = layer.k_norm.as_buf();
            let q_proj = layer.q_proj;
            let k_proj = layer.k_proj;
            let v_proj = layer.v_proj;
            let o_proj = layer.o_proj;
            let g_proj = layer.g_proj;

            // Attention QKV + gate projections consume prepped x_h/x_sum from the
            // previous boundary (or entry) RMSNorm directly.
            tape.project_multi_prepped(
                &[
                    (q_proj, q_buf),
                    (k_proj, k_buf),
                    (v_proj, v_buf),
                    (g_proj, g_buf),
                ],
                x_norm,
                x_h,
                x_sum,
                count,
                use_nax,
                true,
            );
            let invf = if is_sliding {
                self.inv_freq_slide.as_buf()
            } else {
                self.inv_freq_full.as_buf()
            };
            let rotary = if is_sliding { self.rotary_slide } else { self.rotary_full };
            let mscale = if is_sliding { 1.0 } else { 1.346_573_6 };
            {
                let cache = &self.kv[li];
                let ap = self.attn_params(layer, cache, count, base_pos);
                tape.qk_norm_rope_kv_laguna(
                    q_buf,
                    k_buf,
                    v_buf,
                    q_norm,
                    k_norm,
                    invf,
                    cache.k.as_buf(),
                    cache.v.as_buf(),
                    OpsLagunaKvParams {
                        count: count as u32,
                        nq: nq as u32,
                        nk: self.cfg.nk as u32,
                        head_dim: hd as u32,
                        base_pos: base_pos as u32,
                        rotary_dim: rotary as u32,
                        sliding: if is_sliding { self.cfg.sliding_window as u32 } else { 0 },
                        kv_cap: cache.cap as u32,
                        eps,
                        mscale,
                    },
                );
                tape.attn_flash(
                    q_buf,
                    cache.k.as_buf(),
                    cache.v.as_buf(),
                    None,
                    None,
                    None,
                    None,
                    None,
                    None,
                    attn_out,
                    Some(part_ml),
                    Some(part_o),
                    ap,
                );
            }
            tape.softplus_head_gate_prep_xh(attn_out, g_buf, x_h, x_sum, count, nq, hd);
            tape.project_with_prepped_xh(
                o_proj,
                attn_out,
                x_h,
                x_sum,
                attn_proj,
                count,
                use_nax,
                true,
            );

            // x_cur += o_proj ; mlp input = post_attention_layernorm(x_cur)
            // -> x_norm (f32) + x_h/x_sum (prepped) in ONE launch.
            tape.post_pre_norm_xh(
                Some(attn_proj),
                x_cur,
                None,
                Some(post_norm),
                Some(x_h),
                Some(x_sum),
                Some(x_norm),
                None,
                OpsPostPreNormXhParams {
                    count: count as u32,
                    dim: h as u32,
                    flags: mid_flags,
                    tap_stride: 0,
                    tap_offset: 0,
                    post_eps: eps,
                    pre_eps: eps,
                    pad0: 0,
                },
            );

            let mlp_res = if !is_moe {
                let (gp, up, dp) = (
                    self.layers[li].gate_proj.unwrap(),
                    self.layers[li].up_proj.unwrap(),
                    self.layers[li].down_proj.unwrap(),
                );
                tape.project_multi_prepped(
                    &[(gp, mlp_gate), (up, mlp_up)],
                    x_norm,
                    x_h,
                    x_sum,
                    count,
                    use_nax,
                    true,
                );
                tape.swiglu_to_xh(
                    mlp_gate,
                    mlp_up,
                    dense_h,
                    Some(dense_sum),
                    None,
                    count,
                    self.cfg.inter,
                );
                tape.project_with_prepped_xh(
                    dp,
                    mlp_gate,
                    dense_h,
                    dense_sum,
                    mlp_out,
                    count,
                    use_nax,
                    true,
                );
                mlp_out
            } else {
                let router = self.layers[li].router_proj.unwrap();
                let router_bias = self.layers[li].router_bias.as_ref().unwrap().as_buf();
                let sg = self.layers[li].shared_gate.unwrap();
                let su = self.layers[li].shared_up.unwrap();
                let sd = self.layers[li].shared_down.unwrap();
                let planes = self.experts.planes[li].as_ref().unwrap().as_buf();
                // Shared expert consumes prepped mlp input x_h/x_sum directly.
                tape.project_multi_prepped(
                    &[(sg, shared_gate), (su, shared_up)],
                    x_norm,
                    x_h,
                    x_sum,
                    count,
                    use_nax,
                    true,
                );
                tape.swiglu_to_xh(
                    shared_gate,
                    shared_up,
                    shared_h,
                    Some(shared_sum),
                    None,
                    count,
                    self.cfg.shared_inter,
                );
                tape.project_with_prepped_xh(
                    sd,
                    shared_gate,
                    shared_h,
                    shared_sum,
                    shared_out,
                    count,
                    use_nax,
                    true,
                );
                // Router logits (8-bit affine projection; legacy path).
                tape.project(
                    router,
                    x_norm,
                    crate::ops::OpsBuf::NULL,
                    crate::ops::OpsBuf::NULL,
                    route_logits,
                    count,
                    false,
                );
                tape.moe_route(
                    route_logits,
                    Some(router_bias),
                    top_ids,
                    top_wts,
                    OpsRouteParams {
                        count: count as u32,
                        n_experts: self.cfg.n_experts as u32,
                        top_k: self.cfg.top_k as u32,
                        use_sigmoid: 1,
                        has_bias: 1,
                        route_scale: self.cfg.routed_scale,
                    },
                );
                // Routed top-k experts.
                let slots = count * self.cfg.top_k;
                let grid_buckets = if count <= 4 {
                    slots.min(self.cfg.n_experts)
                } else {
                    (self.cfg.n_experts + slots / 8).min(slots)
                };
                let moe_p = OpsMoeParams {
                    count: count as u32,
                    top_k: self.cfg.top_k as u32,
                    hidden: h as u32,
                    inter: self.cfg.moe_inter as u32,
                    fmt: 2,
                    act_mode: 0,
                    gate_cap: 0.0,
                    up_cap: 0.0,
                    n_experts: self.cfg.n_experts as u32,
                    fixed_buckets: 0,
                    tile_m: 0,
                    fuse_flags: 64,
                    norm_eps: eps,
                    conv_inv_scale: 0.0,
                    pad0: 0,
                    pad1: MOE_MID_SCALE.to_bits(),
                };
                if count == 1 {
                    tape.moe_run_decode_fused(
                        x_norm,
                        top_ids,
                        top_wts,
                        planes,
                        moe_mid,
                        moe_out,
                        None,
                        None,
                        None,
                        moe_p,
                    );
                } else if count < 64 {
                    tape.moe_run_grouped_small(
                        x_norm,
                        x_h,
                        None,
                        None,
                        None,
                        None,
                        top_ids,
                        top_wts,
                        planes,
                        moe_mid,
                        moe_slot_out,
                        moe_out,
                        moe_sorted,
                        moe_buckets,
                        Some(moe_bucket_meta),
                        grid_buckets,
                        moe_p,
                    );
                } else {
                    tape.moe_run(
                        x_norm,
                        top_ids,
                        top_wts,
                        planes,
                        moe_mid,
                        Some(moe_slot_out),
                        moe_out,
                        Some(moe_sorted),
                        Some(moe_buckets),
                        Some(moe_bucket_meta),
                        grid_buckets,
                        moe_p,
                    );
                }
                // shared_out += routed ; return as the sublayer output for the fused boundary.
                tape.add_resid(shared_out, moe_out, count * h);
                shared_out
            };

            let tap_idx = capture_layers.and_then(|cl| cl.iter().position(|&l| l == li));
            let (tap_dst, tap_stride, tap_offset, tap_flag) = if let Some(ti) = tap_idx {
                (Some(taps_buf), (n_taps * h) as u32, (ti * h) as u32, 4u32)
            } else {
                (None, 0u32, 0u32, 0u32)
            };
            if li + 1 < self.cfg.num_layers {
                let next_norm = self.layers[li + 1].input_norm.as_buf();
                tape.post_pre_norm_xh(
                    Some(mlp_res),
                    x_cur,
                    None,
                    Some(next_norm),
                    Some(x_h),
                    Some(x_sum),
                    Some(x_norm),
                    tap_dst,
                    OpsPostPreNormXhParams {
                        count: count as u32,
                        dim: h as u32,
                        flags: next_flags | tap_flag,
                        tap_stride,
                        tap_offset,
                        post_eps: eps,
                        pre_eps: eps,
                        pad0: 0,
                    },
                );
            } else {
                // Final residual add (plus optional DFlash tap capture).
                tape.post_pre_norm_xh(
                    Some(mlp_res),
                    x_cur,
                    None,
                    None,
                    None,
                    None,
                    None,
                    tap_dst,
                    OpsPostPreNormXhParams {
                        count: count as u32,
                        dim: h as u32,
                        flags: 2 | tap_flag,
                        tap_stride,
                        tap_offset,
                        post_eps: eps,
                        pre_eps: eps,
                        pad0: 0,
                    },
                );
            }
        }
        let logits_buf = self.scratch.logits.as_buf();
        let n_tiles = (self.cfg.vocab + 511) / 512;
        let mut head_mode = 0u8; // 0 advance, 1 project logits, 2 single greedy, 3 batch greedy
        if verify_all {
            tape.post_pre_norm_xh(
                None,
                x_cur,
                None,
                Some(self.final_norm.as_buf()),
                Some(x_h),
                Some(x_sum),
                Some(x_norm),
                None,
                OpsPostPreNormXhParams {
                    count: count as u32,
                    dim: h as u32,
                    flags: 8 | 16 | 32 | 64,
                    tap_stride: 0,
                    tap_offset: 0,
                    post_eps: eps,
                    pre_eps: eps,
                    pad0: 0,
                },
            );
            tape.lm_head_batch_prepped(
                self.head,
                x_norm,
                x_h,
                x_sum,
                true,
                Some(self.scratch.win_ids.as_buf()),
                Some(self.scratch.win_vals.as_buf()),
                None,
                logits_buf,
                count,
                h,
                self.cfg.vocab,
                self.cfg.vocab,
                false,
                0.0,
                n_tiles,
            );
            head_mode = 3;
        } else if matches!(mode, ChunkMode::EmitLast { .. }) {
            let head_in = self.scratch.head_in.as_buf();
            tape.rms_norm(
                x_cur.at((count - 1) * h * 4),
                None,
                Some(self.final_norm.as_buf()),
                head_in,
                1,
                h,
                eps,
                0.0,
            );
            tape.prep_half_sum(head_in, x_h, x_sum, 1, h);
            if want_greedy_last && !want_logits {
                tape.lm_head_greedy_prepped(
                    self.head,
                    head_in,
                    Some(x_h),
                    Some(x_sum),
                    self.scratch.win_ids.as_buf(),
                    self.scratch.win_vals.as_buf(),
                    logits_buf,
                    self.cfg.vocab,
                    self.cfg.vocab,
                    0.0,
                );
                head_mode = 2;
            } else {
                tape.project_with_prepped_xh(
                    self.head,
                    head_in,
                    x_h,
                    x_sum,
                    logits_buf,
                    1,
                    use_nax,
                    true,
                );
                head_mode = 1;
            }
        }
        let res = tape.execute(gpu, &self.experts.slab_handles);
        self.tape = tape;
        res?;

        let mut winners = Vec::new();
        if head_mode == 3 {
            let ids = self.scratch.win_ids.as_slice::<u32>(count * n_tiles);
            let vals = self.scratch.win_vals.as_slice::<f32>(count * n_tiles);
            winners.reserve(count);
            for row in 0..count {
                let mut best_v = f32::NEG_INFINITY;
                let mut best_i = u32::MAX;
                let r_off = row * n_tiles;
                for (&id, &v) in ids[r_off..r_off + n_tiles]
                    .iter()
                    .zip(vals[r_off..r_off + n_tiles].iter())
                {
                    if v.is_nan() {
                        return Err(format!("non-finite laguna logit at row {row}"));
                    }
                    if v > best_v || (v == best_v && id < best_i) {
                        best_v = v;
                        best_i = id;
                    }
                }
                if !best_v.is_finite() || best_i as usize >= self.cfg.vocab {
                    return Err(format!("invalid laguna greedy token at row {row}"));
                }
                winners.push(best_i);
            }
        } else if want_greedy_last && (head_mode == 2 || head_mode == 1) {
            let mut best = f32::MIN;
            let mut best_id = 0usize;
            if head_mode == 2 {
                let win_ids = self.scratch.win_ids.as_slice::<u32>(n_tiles);
                let win_vals = self.scratch.win_vals.as_slice::<f32>(n_tiles);
                for (&i, &v) in win_ids.iter().zip(win_vals.iter()) {
                    let idx = i as usize;
                    if idx < self.cfg.vocab && v.is_finite() && (v > best || (v == best && idx < best_id)) {
                        best = v;
                        best_id = idx;
                    }
                }
            } else {
                let logits_slice = self.scratch.logits.as_slice::<f32>(self.cfg.vocab);
                for (i, &v) in logits_slice.iter().enumerate() {
                    if v.is_finite() && v > best {
                        best = v;
                        best_id = i;
                    }
                }
            }
            if !best.is_finite() {
                return Err("laguna non-finite logits".into());
            }
            winners.push(best_id as u32);
        }
        let logits = if want_logits && head_mode == 1 {
            self.scratch.logits.as_slice::<f32>(self.cfg.vocab).to_vec()
        } else {
            Vec::new()
        };
        let mut captured = Vec::new();
        if n_taps > 0 && capture_skip < count {
            let taps = self.scratch.taps.as_slice::<f32>(count * n_taps * h);
            captured.reserve(count - capture_skip);
            for row in capture_skip..count {
                let off = row * n_taps * h;
                captured.push(taps[off..off + n_taps * h].to_vec());
            }
        }
        Ok((logits, winners, captured))
    }
}
