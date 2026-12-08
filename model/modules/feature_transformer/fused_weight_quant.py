"""One-pass merge + fake quantization of the feature-transformer weight.

``ComposedFeatureTransformer.merged_weight_and_bias(fake_quantize_weights=True)`` builds the effective
weight as ``cat([w, w_k + virtual.repeat(NB, 1), ...])`` and fake-quantizes it with the STE
``hard + (x - x.detach())``. For the default model that is a ~570 MB tensor, and the chain of
repeat / add / cat / mul / round / div / sub / add makes about eight full passes over it every step,
plus their backward. Here one kernel writes ``round((w + v) * s) * (1 / s)`` per feature segment
straight into the merged tensor, and the backward hands each weight its slice of the merged gradient
(the STE gradient is the identity) and reduces the virtual weight's slice over the buckets.

The result is bit-identical to the reference chain: PyTorch's CUDA ``mul``/``div`` by a Python scalar
compute in fp32 with ``float(s)`` and ``float(1) / float(s)``, ``round`` is round-half-to-even
(``rint``), ``x - x.detach()`` is exactly zero, and the virtual gradient is the same
``view(NB, nv, L).sum(0)`` that ``repeat``'s backward performs.
"""

from __future__ import annotations

import numpy as np
import torch

from ...cupy_utils import HAS_CUPY, compile_kernel, cupy_stream

_SRC = r"""
// out = rint((w + v) * s) * inv, 16 B per access. Thread j owns float4 j of the virtual weight (or of
// the whole segment when there is none) and walks the nb buckets, so each virtual element is read
// once.
extern "C" __global__ void merge_quant(float4* __restrict__ out, const float4* __restrict__ w,
                                       const float4* __restrict__ v, int vn4, int nb,
                                       float s, float inv) {
    for (int j = blockIdx.x * blockDim.x + threadIdx.x; j < vn4; j += blockDim.x * gridDim.x) {
        const float4 a = v != nullptr ? v[j] : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        for (int b = 0; b < nb; ++b) {
            const long long i = (long long)b * vn4 + j;
            float4 x = w[i];
            if (v != nullptr) { x.x = x.x + a.x; x.y = x.y + a.y; x.z = x.z + a.z; x.w = x.w + a.w; }
            out[i] = make_float4(rintf(x.x * s) * inv, rintf(x.y * s) * inv, rintf(x.z * s) * inv, rintf(x.w * s) * inv);
        }
    }
}

extern "C" __global__ void merge_quant_factors(
    float4* __restrict__ out,
    const float4* __restrict__ w,
    int nrows, int cols4,
    const float4* __restrict__ v0, const int* __restrict__ m0,
    const float4* __restrict__ v1, const int* __restrict__ m1,
    const float4* __restrict__ v2, const int* __restrict__ m2,
    const float4* __restrict__ v3, const int* __restrict__ m3,
    float s, float inv, int do_quant) {
    const long long total = (long long)nrows * cols4;
    for (long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x;
         idx < total;
         idx += (long long)blockDim.x * gridDim.x) {
        int r = (int)(idx / cols4);
        int c = (int)(idx - (long long)r * cols4);
        float4 x = w[idx];
        if (v0 != nullptr) {
            int g = m0[r];
            if (g >= 0) {
                float4 a = v0[(long long)g * cols4 + c];
                x.x += a.x; x.y += a.y; x.z += a.z; x.w += a.w;
            }
        }
        if (v1 != nullptr) {
            int g = m1[r];
            if (g >= 0) {
                float4 a = v1[(long long)g * cols4 + c];
                x.x += a.x; x.y += a.y; x.z += a.z; x.w += a.w;
            }
        }
        if (v2 != nullptr) {
            int g = m2[r];
            if (g >= 0) {
                float4 a = v2[(long long)g * cols4 + c];
                x.x += a.x; x.y += a.y; x.z += a.z; x.w += a.w;
            }
        }
        if (v3 != nullptr) {
            int g = m3[r];
            if (g >= 0) {
                float4 a = v3[(long long)g * cols4 + c];
                x.x += a.x; x.y += a.y; x.z += a.z; x.w += a.w;
            }
        }
        if (do_quant) {
            out[idx] = make_float4(rintf(x.x * s) * inv, rintf(x.y * s) * inv,
                                   rintf(x.z * s) * inv, rintf(x.w * s) * inv);
        } else {
            out[idx] = x;
        }
    }
}
"""


# Grid of the kernel's grid-stride loop: enough blocks to occupy the GPU; the loop covers the rest.
_MAX_BLOCKS = 82 * 16


def segments_of(features):
    """[(weight, virtual_weight or None, num_buckets)] for the feature set, from the layout each feature
    declares (InputFeature.virtual_layout), or None when some feature merges its weight another way
    (then the caller uses merged_weight())."""
    segs = []
    for f in features:
        w = f.weight
        layout = f.virtual_layout()
        if layout is not None:
            v, nb = layout
            if w.shape[0] != v.shape[0] * nb or w.shape[1:] != v.shape[1:]:
                return None
            segs.append((w, v, nb))
        elif f.merged_weight() is w:
            segs.append((w, None, 1))
        else:
            return None
    return segs


def _float4_addressable(t: torch.Tensor) -> bool:
    """A contiguous fp32 CUDA matrix that the kernel can read as 16-byte-aligned float4 rows."""
    return (
        t.is_cuda
        and t.dtype == torch.float32
        and t.is_contiguous()
        and t.dim() == 2
        and t.shape[1] % 4 == 0
        and t.data_ptr() % 16 == 0
        and t.numel() // 4 < 2**31
    )


def usable(segs) -> bool:
    """Whether the kernel can merge these segments; otherwise the caller uses the reference chain."""
    return (
        HAS_CUPY
        and segs is not None
        and all(
            _float4_addressable(w) and (v is None or _float4_addressable(v))
            for w, v, _ in segs
        )
    )


class _MergeFakeQuant(torch.autograd.Function):
    @staticmethod
    @torch.compiler.disable
    def forward(ctx, scale, layout, *params):
        s = np.float32(scale)
        inv = np.float32(1.0) / s
        rows = sum(params[i].shape[0] for i, (has_v, _) in _iter_layout(layout))
        cols = params[0].shape[1]
        out = torch.empty(rows, cols, device=params[0].device, dtype=torch.float32)
        r0 = 0
        with cupy_stream(out.device):
            kernel = compile_kernel(("merge_quant",), _SRC, "merge_quant")
            for i, (has_v, nb) in _iter_layout(layout):
                w = params[i]
                if w.numel():
                    v = params[i + 1] if has_v else None
                    # float4s of the virtual weight, or of the whole weight when there is none
                    n4 = (w if v is None else v).numel() // 4
                    kernel(
                        (min((n4 + 255) // 256, _MAX_BLOCKS),),
                        (256,),
                        (
                            out[r0:].data_ptr(),
                            w.data_ptr(),
                            0 if v is None else v.data_ptr(),
                            np.int32(n4),
                            np.int32(1 if v is None else nb),
                            s,
                            inv,
                        ),
                    )
                r0 += w.shape[0]
        ctx.layout = layout
        ctx.shapes = [p.shape for p in params]
        return out

    @staticmethod
    def backward(ctx, grad):
        grad = grad.contiguous()
        grads = [None] * len(ctx.shapes)
        r0 = 0
        for i, (has_v, nb) in _iter_layout(ctx.layout):
            nr = ctx.shapes[i][0]
            g = grad[r0 : r0 + nr]
            grads[i] = g
            if has_v:
                # the virtual weight is repeated over the buckets: sum its gradient over them
                grads[i + 1] = g.view(nb, *ctx.shapes[i + 1]).sum(0)
            r0 += nr
        return (None, None, *grads)


def _iter_layout(layout):
    """layout: tuple of (has_virtual, num_buckets) per feature; params are w[, v] per feature in order."""
    i = 0
    for has_v, nb in layout:
        yield i, (has_v, nb)
        i += 2 if has_v else 1


def merge_and_fake_quantize(segs, scale):
    layout = tuple((v is not None, nb) for _, v, nb in segs)
    params = [p for w, v, _ in segs for p in ((w, v) if v is not None else (w,))]
    return _MergeFakeQuant.apply(scale, layout, *params)


_VALID_MAP_CACHE: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}


def _valid_pairs(m: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    key = id(m)
    pair = _VALID_MAP_CACHE.get(key)
    if pair is None or pair[0].device != m.device:
        valid_rows = torch.nonzero(m >= 0, as_tuple=False).flatten()
        valid_groups = m[valid_rows].long()
        pair = (valid_rows, valid_groups)
        _VALID_MAP_CACHE[key] = pair
    return pair


def factor_segments_of(features):
    """[(weight, [(v, map), ...])] for features using virtual_factors()."""
    segs = []
    any_factors = False
    for f in features:
        vf = f.virtual_factors()
        if vf:
            any_factors = True
            if len(vf) > 4:
                return None
            segs.append((f.weight, vf))
        elif f.virtual_layout() is None and f.merged_weight() is f.weight:
            segs.append((f.weight, []))
        else:
            return None
    return segs if any_factors else None


def factors_usable(segs) -> bool:
    if not (HAS_CUPY and segs is not None):
        return False
    for w, vf in segs:
        if not _float4_addressable(w):
            return False
        for v, m in vf:
            if not _float4_addressable(v):
                return False
            if not (m.is_cuda and m.dtype == torch.int32 and m.is_contiguous()):
                return False
    return True


class _MergeFactorsFakeQuant(torch.autograd.Function):
    @staticmethod
    @torch.compiler.disable
    def forward(ctx, scale, do_quant, factor_counts, maps, *params):
        s = np.float32(scale)
        inv = np.float32(1.0) / s
        dq = np.int32(1 if do_quant else 0)
        p_idx = 0
        rows = 0
        for nf in factor_counts:
            rows += params[p_idx].shape[0]
            p_idx += 1 + nf
        cols = params[0].shape[1]
        cols4 = cols // 4
        out = torch.empty(rows, cols, device=params[0].device, dtype=torch.float32)

        r0 = 0
        p_idx = 0
        m_idx = 0
        with cupy_stream(out.device):
            kernel = compile_kernel(
                ("merge_quant_factors",), _SRC, "merge_quant_factors"
            )
            for nf in factor_counts:
                w = params[p_idx]
                nr = w.shape[0]
                v_ptrs = [0, 0, 0, 0]
                m_ptrs = [0, 0, 0, 0]
                for k in range(nf):
                    v_ptrs[k] = params[p_idx + 1 + k].data_ptr()
                    m_ptrs[k] = maps[m_idx + k].data_ptr()
                if nr > 0:
                    n4 = nr * cols4
                    kernel(
                        (min((n4 + 255) // 256, _MAX_BLOCKS),),
                        (256,),
                        (
                            out[r0:].data_ptr(),
                            w.data_ptr(),
                            np.int32(nr),
                            np.int32(cols4),
                            v_ptrs[0],
                            m_ptrs[0],
                            v_ptrs[1],
                            m_ptrs[1],
                            v_ptrs[2],
                            m_ptrs[2],
                            v_ptrs[3],
                            m_ptrs[3],
                            s,
                            inv,
                            dq,
                        ),
                    )
                r0 += nr
                p_idx += 1 + nf
                m_idx += nf

        ctx.factor_counts = factor_counts
        ctx.maps = maps
        ctx.shapes = [p.shape for p in params]
        return out

    @staticmethod
    def backward(ctx, grad):
        grad = grad.contiguous()
        grads = [None] * len(ctx.shapes)
        r0 = 0
        p_idx = 0
        m_idx = 0
        cols = grad.shape[1]
        for nf in ctx.factor_counts:
            nr = ctx.shapes[p_idx][0]
            g = grad[r0 : r0 + nr]
            grads[p_idx] = g
            for k in range(nf):
                g_rows = ctx.shapes[p_idx + 1 + k][0]
                # Fast exact reductions for K32H3 regular strides (3 x 32 x 768)
                if nr == 3 * 32 * 768 and g_rows == 768:
                    grads[p_idx + 1 + k] = g.view(3, 32, 768, cols).sum(dim=(0, 1))
                elif nr == 3 * 32 * 768 and g_rows == 32 * 768:
                    grads[p_idx + 1 + k] = g.view(3, 32 * 768, cols).sum(dim=0)
                elif nr == 3 * 32 * 768 and g_rows == 3 * 768:
                    grads[p_idx + 1 + k] = (
                        g.view(3, 32, 768, cols).sum(dim=1).reshape(3 * 768, cols)
                    )
                else:
                    vr, vg = _valid_pairs(ctx.maps[m_idx + k])
                    gv = torch.zeros(g_rows, cols, device=g.device, dtype=g.dtype)
                    gv.index_add_(0, vg, g[vr])
                    grads[p_idx + 1 + k] = gv
            r0 += nr
            p_idx += 1 + nf
            m_idx += nf
        return (None, None, None, None, *grads)


def merge_factors_and_fake_quantize(segs, scale, do_quant: bool):
    factor_counts = tuple(len(vf) for _, vf in segs)
    maps = tuple(m for _, vf in segs for _, m in vf)
    params = [p for w, vf in segs for p in (w, *(v for v, _ in vf))]
    return _MergeFactorsFakeQuant.apply(scale, do_quant, factor_counts, maps, *params)
