#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
LoKr -> 普通 LoRA 转换脚本（PC 端，单文件，只依赖 Python 3 + numpy）

为什么需要它
------------
Metheus Spark（MOSS 优化版）运行期把 LoKr 的 Kronecker 因子 w1 ⊗ w2 展开成完整的权重增量，
等效 rank 往往上千（上限 4096/层），每步乘加和权重体积都放大十几倍，所以生成明显变慢。
本脚本在 PC 上先把 LoKr 展开成完整增量 W = scale * kron(w1, w2)，再做一次 SVD 截断到
rank（默认 128，也可选 64 / 96 / 192），写成普通 PEFT LoRA：

    <base>.lora_A.weight   [rank, in]
    <base>.lora_B.weight   [out, rank]
    <base>.alpha           = rank * scale       （有效缩放 alpha/rank 与原 LoKr 一致）
    <base>.lora_B @ lora_A ≈ scale * kron(w1, w2)

这样 Spark 导入时走普通 LoRA 路径，生成速度恢复正常，体积小很多，视觉上与原 LoKr 基本无损
（脚本会逐层报告相对 Frobenius 误差，默认 rank 128 通常 < 1~3%）。

支持
----
* 完整矩阵 LoKr：<base>.lokr_w1 + <base>.lokr_w2
* 低秩分解 LoKr：<base>.lokr_w1_a/_b、<base>.lokr_w2_a/_b（脚本内先乘回矩阵）
* 单独一侧分解、另一侧完整
* alpha 缩放：<base>.alpha（或 --alpha-scale 强制指定；支持 rs_lora：alpha / sqrt(rank)）
  规则与 LyCORIS / Spark 一致：两侧都是完整矩阵时 scale = 1；有分解时 scale = alpha / lora_dim
* safetensors 常用 dtype：F32 / F16 / BF16 / F64 / F8_E4M3 / F8_E5M2 / 整数
* 大文件流式处理：一次只处理一层，逐层写入临时文件，内存占用主要是一层展开后的矩阵

用法
----
    python3 lokr2lora.py input.safetensors
        -> 生成 input.lora-r128.safetensors

    python3 lokr2lora.py input.safetensors -o moss_lora_r128.safetensors --rank 128
    python3 lokr2lora.py input.safetensors --rank 64 --dtype f16
    python3 lokr2lora.py input.safetensors --list              # 只看有哪些 LoKr 层 / alpha / 维度
    python3 lokr2lora.py input.safetensors --exact             # 精确 SVD（慢但最准）
    python3 lokr2lora.py input.safetensors --iterations 5 --oversample 24   # 更准的随机 SVD

转好的文件直接在 Spark 的「导入 LoRA」里导入即可（与普通 LoRA 完全相同，不再有 LoKr 警告）。
"""
from __future__ import annotations

import argparse
import json
import math
import os
import re
import shutil
import struct
import sys
import tempfile
import time

try:
    import numpy as np
except ImportError:  # pragma: no cover
    sys.stderr.write("需要 numpy：pip install numpy\n")
    raise


# ---------------------------------------------------------------- safetensors 读写

def parse_header(path: str):
    """返回 (header_dict, data_start_offset, metadata_dict)。"""
    with open(path, "rb") as f:
        len_b = f.read(8)
        if len(len_b) != 8:
            raise ValueError("不是 safetensors 文件（文件过短）")
        (hlen,) = struct.unpack("<Q", len_b)
        if hlen <= 0 or hlen > 100 * 1024 * 1024:
            raise ValueError("不是 safetensors 文件（头部长度异常）")
        header = json.loads(f.read(hlen).decode("utf-8"))
    meta = header.get("__metadata__") or {}
    if not isinstance(meta, dict):
        meta = {}
    return header, 8 + hlen, {str(k): str(v) for k, v in meta.items()}


def dtype_np(dtype: str):
    return {
        "F32": np.float32, "F16": np.float16, "F64": np.float64,
        "I64": np.int64, "I32": np.int32, "I16": np.int16, "I8": np.int8, "U8": np.uint8,
    }.get(dtype)


def _fp8_table(e4m3: bool):
    """F8_E4M3FN / F8_E5M2 的 256 项查表（返回 float32 数组）。"""
    tab = np.zeros(256, dtype=np.float32)
    for b in range(256):
        sign = -1.0 if (b & 0x80) else 1.0
        if e4m3:
            e = (b >> 3) & 0x0F
            m = b & 0x07
            if e == 0x0F and m == 0x07:
                v = float("nan")
            elif e == 0:
                v = math.ldexp(m, -9)          # m * 2^-9
            else:
                v = math.ldexp(1.0 + m / 8.0, e - 7)
        else:
            e = (b >> 2) & 0x1F
            m = b & 0x03
            if e == 0x1F:
                v = float("nan") if m else float("inf")
            elif e == 0:
                v = math.ldexp(m, -16)         # m * 2^-16
            else:
                v = math.ldexp(1.0 + m / 4.0, e - 15)
        tab[b] = sign * v
    return tab


_FP8_E4M3 = _fp8_table(True)
_FP8_E5M2 = _fp8_table(False)


def decode_tensor(raw: bytes, dtype: str, shape):
    """把 safetensors 里的原始字节解成 numpy 数组（float 类返回 float32，整数类返回 float32/原类型）。"""
    dt = dtype_np(dtype)
    if dt is not None:
        arr = np.frombuffer(raw, dtype=np.dtype(dt).newbyteorder("<"))
        if dtype in ("F32", "F16", "F64"):
            arr = arr.astype(np.float32, copy=False)
        elif dtype in ("I64", "I32", "I16", "I8", "U8"):
            arr = arr.astype(np.float32)
    elif dtype == "BF16":
        u = np.frombuffer(raw, dtype="<u2").astype(np.uint32)
        arr = (u << 16).view(np.float32).copy()
    elif dtype == "F8_E4M3":
        arr = _FP8_E4M3[np.frombuffer(raw, dtype=np.uint8)]
    elif dtype == "F8_E5M2":
        arr = _FP8_E5M2[np.frombuffer(raw, dtype=np.uint8)]
    else:
        raise ValueError(f"不支持的 dtype: {dtype}")
    try:
        return arr.reshape(tuple(int(s) for s in shape))
    except Exception as e:
        raise ValueError(f"张量形状不匹配：{shape} vs {arr.size} ({e})")


def read_tensor(path: str, data_start: int, header, name: str):
    info = header[name]
    a, b = info["data_offsets"]
    with open(path, "rb") as f:
        f.seek(data_start + a)
        raw = f.read(b - a)
    return decode_tensor(raw, info["dtype"], info["shape"])


def read_scalar(path: str, data_start: int, header, name: str) -> float:
    arr = read_tensor(path, data_start, header, name)
    if arr.size < 1:
        raise ValueError(f"{name} 是空张量")
    return float(arr.reshape(-1)[0])


def encode_array(arr: np.ndarray, dtype: str) -> bytes:
    arr = np.ascontiguousarray(arr)
    if dtype == "F16":
        return arr.astype("<f2").tobytes()
    if dtype == "F32":
        return arr.astype("<f4").tobytes()
    if dtype == "BF16":
        f = arr.astype("<f4")
        u = f.view("<u4")
        # round to nearest even
        lsb = (u >> 16) & 1
        rounded = (u + 0x7FFF + lsb) >> 16
        return rounded.astype("<u2").tobytes()
    raise ValueError(f"输出 dtype 不支持：{dtype}")


def write_safetensors(out_path: str, items, metadata):
    """
    items: [(name, dtype, shape, bytes)]，按顺序写入。
    先写数据到临时文件，再写 头部 + 数据，避免把所有输出都留在内存里。
    """
    header = {"__metadata__": {str(k): str(v) for k, v in metadata.items()}}
    offset = 0
    tmp_data = tempfile.NamedTemporaryFile(delete=False, dir=os.path.dirname(os.path.abspath(out_path)) or ".")
    try:
        for name, dtype, shape, raw in items:
            header[name] = {"dtype": dtype, "shape": [int(x) for x in shape], "data_offsets": [offset, offset + len(raw)]}
            tmp_data.write(raw)
            offset += len(raw)
        tmp_data.close()
        header_bytes = json.dumps(header, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
        # safetensors 的头部按 8 字节对齐（不是必须但各实现都这么写，便于 mmap）
        pad = (-len(header_bytes)) % 8
        if pad:
            # JSON 末尾补空格
            header_bytes += b" " * pad
        with open(out_path, "wb") as out:
            out.write(struct.pack("<Q", len(header_bytes)))
            out.write(header_bytes)
            with open(tmp_data.name, "rb") as src:
                shutil.copyfileobj(src, out, length=16 * 1024 * 1024)
    finally:
        try:
            tmp_data.close()
        except Exception:
            pass
        try:
            os.unlink(tmp_data.name)
        except Exception:
            pass


# ---------------------------------------------------------------- LoKr 识别与缩放

LOKR_KEY = re.compile(r"^(.*)\.lokr_(w1|w2)(?:_([ab]))?$")


def find_lokr_bases(header):
    """返回排序后的 LoKr base 列表。"""
    bases = set()
    for k in header.keys():
        if k == "__metadata__":
            continue
        m = LOKR_KEY.match(k)
        if m:
            bases.add(m.group(1))
    return sorted(bases)


def get_matrix(path, data_start, header, base, which):
    """读取一侧因子；分解形式先乘回矩阵。返回 (matrix float32, is_factorized, inner_rank_or_None)。"""
    full_name = f"{base}.lokr_{which}"
    if full_name in header:
        return read_tensor(path, data_start, header, full_name).astype(np.float32, copy=False), False, None
    a_name, b_name = f"{full_name}_a", f"{full_name}_b"
    if a_name in header and b_name in header:
        a = read_tensor(path, data_start, header, a_name).astype(np.float32, copy=False)
        b = read_tensor(path, data_start, header, b_name).astype(np.float32, copy=False)
        if a.ndim != 2 or b.ndim != 2 or a.shape[1] != b.shape[0]:
            raise ValueError(f"{base}.lokr_{which}: 因子形状不匹配 {a.shape} @ {b.shape}")
        inner = int(b.shape[0])
        return (a @ b).astype(np.float32, copy=False), True, inner
    return None, False, None


def rs_lora_from_metadata(meta: dict) -> bool:
    s = meta.get("ss_network_args") or ""
    if not s:
        return False
    try:
        o = json.loads(s)
        if isinstance(o, dict):
            for k, v in o.items():
                if str(k).lower() == "rs_lora":
                    return str(v).strip().lower() in ("1", "true", "yes", "on")
    except Exception:
        pass
    m = re.search(r"rs_lora\s*[=:]\s*[\"']?([A-Za-z0-9]+)", s, re.I)
    return bool(m and m.group(1).lower() in ("1", "true", "yes", "on"))


def lokr_scale(path, data_start, header, meta, base, w1_factored, w1_rank, w2_factored, w2_rank,
               force_scale, rs_flag):
    """
    与 Spark/LyCORIS 一致的缩放规则：
      * 只有分解形式才使用 alpha / lora_dim（lora_dim = 因子的内秩）
      * 两侧都是完整矩阵时 scale = 1（alpha 不参与，等价于 LyCORIS 强制 alpha = lora_dim）
      * rs_lora: 分母改成 sqrt(lora_dim)
      * --alpha-scale 强制覆盖（脚本直接乘的额外倍率，也会写进 alpha）
    """
    if force_scale is not None:
        return float(force_scale), "命令行指定"
    if not w1_factored and not w2_factored:
        return 1.0, "完整矩阵（按规则 scale=1）"
    dim = w2_rank if w2_factored and w2_rank else (w1_rank if w1_factored and w1_rank else None)
    if not dim:
        return 1.0, "无分解秩"
    alpha = None
    for cand in (f"{base}.alpha", f"{base}.lora_alpha", f"{base}.alpha_weight"):
        if cand in header:
            try:
                alpha = read_scalar(path, data_start, header, cand)
            except Exception:
                alpha = None
            break
    if alpha is None or alpha == 0:
        alpha = float(dim)              # LyCORIS 默认 alpha = lora_dim -> scale 1
    rs = rs_lora_from_metadata(meta) if rs_flag is None else rs_flag
    denom = math.sqrt(dim) if rs else float(dim)
    return alpha / denom, f"alpha={alpha:g} / {'sqrt(' if rs else ''}{dim}{')' if rs else ''}"


# ---------------------------------------------------------------- SVD 截断

def randomized_svd(A: np.ndarray, rank: int, oversample: int = 16, iterations: int = 4, seed: int = 0):
    """
    随机化 SVD（Halko-Martinsson-Tropp 幂迭代）：
      A ≈ U[:, :r] diag(S[:r]) Vt[:r, :]
    返回 (U, S, Vt, residual_ratio)。对 LoRA 截断，128 秩下与精确 SVD 几乎没有差别，但快得多。
    """
    m, n = A.shape
    k = min(rank, m, n)
    l = min(min(m, n), max(k + oversample, k + 4))
    if k == 0:
        raise ValueError("rank 必须 >= 1")
    rng = np.random.default_rng(seed)
    if l >= min(m, n) or k * 4 >= min(m, n):
        # 已经接近满秩，直接精确 SVD
        U, S, Vt = np.linalg.svd(A, full_matrices=False)
        U, S, Vt = U[:, :k], S[:k], Vt[:k, :]
    else:
        # 用短边做投影，加速
        transposed = m < n
        M = A.T if transposed else A
        mm, nn = M.shape
        Omega = rng.standard_normal((nn, l), dtype=np.float32)
        Q, _ = np.linalg.qr(M @ Omega)
        for _ in range(max(0, iterations)):
            Q, _ = np.linalg.qr(M.T @ Q)
            Q, _ = np.linalg.qr(M @ Q)
        B = Q.T @ M                                # [l, nn]
        Ub, S, Vt = np.linalg.svd(B, full_matrices=False)
        U = Q @ Ub
        U, S, Vt = U[:, :k], S[:k], Vt[:k, :]
        if transposed:
            # M = A.T = U S Vt  ->  A = V S U.T
            U, Vt = Vt.T, U.T
    return U.astype(np.float32, copy=False), S.astype(np.float32, copy=False), Vt.astype(np.float32, copy=False)


def exact_svd(A: np.ndarray, rank: int):
    U, S, Vt = np.linalg.svd(A, full_matrices=False)
    k = min(rank, U.shape[1], Vt.shape[0])
    return U[:, :k], S[:k], Vt[:k, :]


def residual_error(A: np.ndarray, U, S, Vt) -> float:
    """||A - U diag(S) Vt||_F / ||A||_F（大矩阵分块算，避免额外大临时量）。"""
    na = float(np.linalg.norm(A))
    if na == 0.0:
        return 0.0
    # 先算 A 与近似的差的平方范数：||A||^2 - 2<A, approx> + ||approx||^2
    # <A, U S Vt> = sum(S * diag(U^T A V))，这里直接分块算 B = A @ Vt.T  -> [m, k]
    VtT = np.ascontiguousarray(Vt.T)
    UT = np.ascontiguousarray(U.T)
    # B1 = A @ VtT  (m x k)，B2 = UT @ B1 (k x k)
    B1 = A @ VtT
    B2 = UT @ B1
    inner = float(np.sum(S * np.diag(B2)))
    approx_sq = float(np.sum(S * S))
    diff_sq = na * na - 2.0 * inner + approx_sq
    if diff_sq < 0:
        diff_sq = 0.0
    del B1, B2
    return math.sqrt(diff_sq) / na


# ---------------------------------------------------------------- 主转换

def convert(args):
    src = args.input
    if not os.path.isfile(src):
        raise SystemExit(f"找不到输入文件：{src}")
    header, data_start, meta = parse_header(src)
    bases = find_lokr_bases(header)
    if not bases:
        raise SystemExit("这个文件里没有发现 LoKr 张量（lokr_w1 / lokr_w1_a 等）。\n"
                         "如果它已经是普通 LoRA，直接导入即可；本脚本只负责 LoKr -> 普通 LoRA。")

    rank = max(1, int(args.rank))
    out_dtype = args.dtype.upper()
    if out_dtype not in ("F16", "BF16", "F32"):
        raise SystemExit("--dtype 只能是 f16 / bf16 / f32")

    if args.list:
        print(f"文件：{src}")
        print(f"LoKr 层数：{len(bases)}")
        for b in bases:
            try:
                w1, f1, r1 = get_matrix(src, data_start, header, b, "w1")
                w2, f2, r2 = get_matrix(src, data_start, header, b, "w2")
                o = (w1.shape[0] * w2.shape[0]) if w1 is not None and w2 is not None else 0
                i = (w1.shape[1] * w2.shape[1]) if w1 is not None and w2 is not None else 0
                sc, why = lokr_scale(src, data_start, header, meta, b, f1, r1, f2, r2, args.alpha_scale, args.rs_lora)
                has_alpha = f"{b}.alpha" in header
                print(f"  {b}: w1={tuple(w1.shape) if w1 is not None else None}{' (分解)' if f1 else ''} "
                      f"w2={tuple(w2.shape) if w2 is not None else None}{' (分解)' if f2 else ''} "
                      f"-> [{o}, {i}]  scale={sc:.6g} ({why}) alpha={has_alpha}")
            except Exception as e:
                print(f"  {b}: 读取失败 {e}")
        return

    out = args.output
    if not out:
        stem, _ = os.path.splitext(src)
        out = f"{stem}.lora-r{rank}.safetensors"
    if os.path.abspath(out) == os.path.abspath(src):
        raise SystemExit("输出文件不能覆盖输入文件")
    if os.path.exists(out) and not args.force:
        raise SystemExit(f"输出文件已存在：{out}（加 --force 覆盖）")

    meta_out = dict(meta)
    meta_out["ss_network_module"] = "networks.lora"
    meta_out["ss_network_dim"] = str(rank)
    meta_out["lokr2lora"] = json.dumps({"source": os.path.basename(src), "rank": rank, "dtype": out_dtype}, ensure_ascii=False)

    items = []
    report = []
    total_t0 = time.time()
    total_params = 0
    max_err = 0.0
    weighted_err_sq = 0.0
    weighted_norm_sq = 0.0
    skipped_bases = []
    extra_keys = set(header.keys()) - {"__metadata__"}
    used_extra = set()

    print(f"输入：{src}  ({os.path.getsize(src) / (1 << 20):.1f} MB)")
    print(f"输出：{out}  ·  rank={rank}  ·  dtype={out_dtype}  ·  {len(bases)} 个 LoKr 层")
    if not args.exact:
        print(f"SVD：随机化（oversample={args.oversample}, 幂迭代={args.iterations}）")
    else:
        print("SVD：精确 SVD（较慢，最准）")

    for bi, base in enumerate(bases, 1):
        t0 = time.time()
        try:
            w1, f1, r1 = get_matrix(src, data_start, header, base, "w1")
            w2, f2, r2 = get_matrix(src, data_start, header, base, "w2")
            if w1 is None or w2 is None:
                raise ValueError("缺少 w1 或 w2")
            if w1.ndim != 2 or w2.ndim != 2:
                raise ValueError(f"不是 2D 线性层因子：w1={w1.shape} w2={w2.shape}")
            out_dim = int(w1.shape[0] * w2.shape[0])
            in_dim = int(w1.shape[1] * w2.shape[1])
            scale, why = lokr_scale(src, data_start, header, meta, base, f1, r1, f2, r2, args.alpha_scale, args.rs_lora)
            if scale == 0:
                raise ValueError("scale 为 0")
            k = min(rank, out_dim, in_dim)
            if k <= 0:
                raise ValueError(f"维度为 0：[{out_dim}, {in_dim}]")
            if not args.quiet:
                print(f"[{bi}/{len(bases)}] {base}  [{out_dim} x {in_dim}] · scale {scale:.5g} ({why}) ...", end="", flush=True)
            # 完整展开 Kronecker 积（float32）
            W = np.kron(w1.astype(np.float32, copy=False), w2.astype(np.float32, copy=False))
            if W.shape != (out_dim, in_dim):
                W = W.reshape(out_dim, in_dim)
            del w1, w2
            norm_w = float(np.linalg.norm(W))
            if args.exact:
                U, S, Vt = exact_svd(W, k)
            else:
                U, S, Vt = randomized_svd(W, k, oversample=args.oversample, iterations=args.iterations,
                                          seed=args.seed + bi)
            if args.check_error:
                err = residual_error(W, U, S, Vt)
            else:
                # 用奇异值尾部能量估算（精确 SVD 时是准确值；随机 SVD 时只作参考）
                tail_sq = 0.0
                if k < min(out_dim, in_dim):
                    # 近似：W 的 Frobenius 根号与保留奇异值的能量
                    kept = float(np.sum(S.astype(np.float64) ** 2))
                    tail_sq = max(0.0, norm_w * norm_w - kept)
                err = math.sqrt(tail_sq) / norm_w if norm_w > 0 else 0.0
            del W
            # 普通 PEFT LoRA：delta = (alpha / rank) * B @ A
            # A = Vt (r x in)，B = U * S (out x r)，alpha = r * scale  => alpha/rank = scale
            alpha_val = float(k) * float(scale)
            A = Vt[:k, :].astype(np.float32, copy=False)
            B = (U[:, :k] * S[:k][None, :]).astype(np.float32, copy=False)
            # 输出（按行/列 shape 校验）
            if A.shape != (k, in_dim) or B.shape != (out_dim, k):
                raise ValueError(f"内部形状错误 A={A.shape} B={B.shape}")
            items.append((f"{base}.lora_A.weight", out_dtype, (k, in_dim), encode_array(A, out_dtype)))
            items.append((f"{base}.lora_B.weight", out_dtype, (out_dim, k), encode_array(B, out_dtype)))
            items.append((f"{base}.alpha", "F32", (), encode_array(np.array(alpha_val, dtype=np.float32), "F32")))
            # 该 base 原来的 alpha（以及旧 lokr 张量）不复制；其他额外张量按需复制
            used_extra.update(k for k in extra_keys if k.startswith(base + ".") and k != base + ".alpha")
            total_params += k * (in_dim + out_dim)
            max_err = max(max_err, err)
            if norm_w > 0:
                weighted_err_sq += (err * norm_w) ** 2
                weighted_norm_sq += norm_w * norm_w
            report.append((base, out_dim, in_dim, k, scale, err, time.time() - t0))
            if not args.quiet:
                print(f" r={k}  相对误差 {err * 100:.2f}%  ({time.time() - t0:.1f}s)")
            del A, B, U, S, Vt
        except Exception as e:
            skipped_bases.append((base, str(e)))
            if not args.quiet:
                print(f" 跳过：{e}")

    if not items:
        raise SystemExit("没有任何 LoKr 层转换成功。请检查文件是否为本脚本支持的 LoKr 格式。")

    # 附带其他非 LoKr 张量（如 dora_scale / 其他普通 LoRA 层）：默认仅在 --keep-extra 时保留
    if args.keep_extra:
        for k in sorted(extra_keys - used_extra):
            # 不复制原 alpha（已由新 alpha 取代）
            if LOKR_KEY.match(k):
                continue
            info = header[k]
            raw = read_tensor(src, data_start, header, k)
            # 原样重新编码为原 dtype 会复杂（fp8 等），这里保留原字节
            a, b = info["data_offsets"]
            with open(src, "rb") as f:
                f.seek(data_start + a)
                items.append((k, info["dtype"], tuple(info["shape"]), f.read(b - a)))

    # 写文件
    t0 = time.time()
    write_safetensors(out, items, meta_out)
    write_t = time.time() - t0
    size_mb = os.path.getsize(out) / (1 << 20)
    total_t = time.time() - total_t0
    weighted_err = math.sqrt(weighted_err_sq / weighted_norm_sq) * 100 if weighted_norm_sq > 0 else 0.0

    print("\n—— 转换完成 ——")
    print(f"成功：{len(report)} / {len(bases)} 层" + (f"，跳过 {len(skipped_bases)} 层" if skipped_bases else ""))
    for base, msg in skipped_bases:
        print(f"  跳过 {base}: {msg}")
    print(f"新 LoRA 参数：{total_params / 1e6:.2f} M  ·  文件大小 {size_mb:.1f} MB")
    print(f"误差：最大 {max_err * 100:.2f}%  ·  按权重能量加权 {weighted_err:.2f}%  "
          f"（越低越好；秩越高越小）")
    print(f"耗时：{total_t:.1f}s（写出 {write_t:.1f}s）")
    if max_err > 0.08:
        print("提示：有层误差超过 8%，如在意画质可提高 --rank（如 128/192）或用 --exact 再转。")
    elif max_err > 0.03:
        print("提示：误差略高，可试 --rank 128 或 --iterations 5。")
    print(f"输出文件：{os.path.abspath(out)}")
    print("把它当作普通 LoRA 导入 Spark 即可（不会再触发 LoKr 独占与慢速提示）。")


def main():
    ap = argparse.ArgumentParser(
        description="把 LoKr（Kronecker 因子）展开并 SVD 截断成普通 LoRA safetensors（给 Metheus Spark 用）",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__.split("用法\n----\n", 1)[-1] if "用法\n----\n" in __doc__ else None,
    )
    ap.add_argument("input", help="输入 LoKr .safetensors 文件")
    ap.add_argument("-o", "--output", help="输出文件（默认 <输入名>.lora-r<rank>.safetensors）")
    ap.add_argument("--rank", type=int, default=128, help="截断后的 LoRA 秩（默认 128；常用 64/96/128/192）")
    ap.add_argument("--dtype", default="f16", help="输出数据类型：f16（默认）/ bf16 / f32")
    ap.add_argument("--exact", action="store_true", help="使用精确 SVD（慢，但最准；默认随机化 SVD）")
    ap.add_argument("--oversample", type=int, default=16, help="随机 SVD 过采样（默认 16）")
    ap.add_argument("--iterations", type=int, default=4, help="随机 SVD 幂迭代次数（默认 4）")
    ap.add_argument("--seed", type=int, default=0, help="随机种子")
    ap.add_argument("--alpha-scale", type=float, default=None,
                    help="强制指定要乘到展开矩阵上的总缩放（默认按文件里的 alpha / lora_dim 规则）")
    rs_group = ap.add_mutually_exclusive_group()
    rs_group.add_argument("--rs-lora", dest="rs_lora", action="store_true", default=None, help="强制按 rsLoRA 缩放（alpha/sqrt(r)）")
    rs_group.add_argument("--no-rs-lora", dest="rs_lora", action="store_false", help="强制不使用 rsLoRA")
    ap.add_argument("--list", action="store_true", help="只列出文件里的 LoKr 层与缩放，不转换")
    ap.add_argument("--keep-extra", action="store_true", help="把文件里非 LoKr 的其他张量原样带到输出里")
    ap.add_argument("--check-error", action="store_true", help="实际重算截断后的误差（更准，略慢）")
    ap.add_argument("--force", action="store_true", help="覆盖已存在的输出文件")
    ap.add_argument("--quiet", action="store_true", help="安静模式（只输出最终摘要）")
    args = ap.parse_args()
    try:
        convert(args)
    except SystemExit:
        raise
    except KeyboardInterrupt:
        print("\n已取消", file=sys.stderr)
        sys.exit(130)
    except Exception as e:
        print(f"错误：{e}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
