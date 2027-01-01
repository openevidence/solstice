"""Self-contained tests for zero-dependency PBX v1 (.pbx) ingestion across all SOLSTICE entry points."""
from __future__ import annotations

import base64
import json
import struct
import zlib
from pathlib import Path

import numpy as np
import pytest
import scipy.sparse as sp

import solstice
from solstice.anndata_io import _normalize_cp10k_log1p
from solstice._pbx import (
    CODEC_DEFLATE,
    CODEC_NONE,
    ESCAPE,
    HEADER_LENGTH,
    MAGIC,
    PbxError,
    VERSION,
    is_pbx_source,
    load_pbx,
)


def _shuffle(arr: np.ndarray) -> bytes:
    b = np.ascontiguousarray(arr).view(np.uint8)
    w = arr.dtype.itemsize
    if w == 1:
        return b.tobytes()
    return np.ascontiguousarray(b.reshape(-1, w).T).tobytes()


def _deflate_raw(raw: bytes) -> bytes:
    co = zlib.compressobj(level=6, wbits=-15)
    return co.compress(raw) + co.flush()


def _encode_shard(indptr: np.ndarray, indices: np.ndarray, data: np.ndarray, lut_map: dict[float, int], width: int) -> bytes:
    sizes = np.diff(indptr).astype("<u4")
    dt = np.dtype("<u2") if width == 2 else np.dtype("<u4")
    idx = indices.astype(dt, copy=False)
    gaps = np.empty_like(idx)
    if len(idx):
        gaps[0] = idx[0]
        if len(idx) > 1:
            gaps[1:] = idx[1:] - idx[:-1]
    codes = np.empty(len(data), dtype=np.uint8)
    escapes = []
    for i, v in enumerate(data.astype(np.float32)):
        c = lut_map.get(float(v))
        if c is None:
            codes[i] = ESCAPE
            escapes.append(float(v))
        else:
            codes[i] = c
    parts = [_shuffle(sizes), _shuffle(gaps), codes.tobytes()]
    if escapes:
        parts.append(_shuffle(np.asarray(escapes, dtype="<f4")))
    return b"".join(parts)


def write_synthetic_pbx(
    path: Path,
    X: sp.csr_matrix,
    coords: np.ndarray | None,
    gene_names: list[str],
    *,
    slices: list[str] | None = None,
    cell_codec: int = CODEC_DEFLATE,
    spatial_block: str = "cell/spatial",
    meta_extra: dict | None = None,
    gene_ids: list[str] | None = None,
) -> Path:
    """Write a valid PBX1 v1 file using only stdlib + numpy/scipy for offline CI tests."""
    X_csr = X.tocsr().astype(np.float32)
    X_csc = X_csr.tocsc()
    n_cells, n_genes = X_csr.shape

    uniq, cnts = np.unique(X_csr.data, return_counts=True) if X_csr.nnz else (np.array([], np.float32), np.array([], np.int64))
    order_u = np.argsort(-cnts, kind="stable")[:254]
    lut = uniq[order_u].astype("<f4")
    lut_map = {float(v): i for i, v in enumerate(lut)}

    data_buf = bytearray()
    blocks = []

    def add_block(name: str, arrays_meta: list[dict], raw: bytes, extra: dict | None = None) -> None:
        packed = _deflate_raw(raw)
        crc = zlib.crc32(packed) & 0xFFFFFFFF
        off = len(data_buf)
        data_buf.extend(packed)
        blk = {"name": name, "offset": off, "size": len(packed), "raw": len(raw), "codec": CODEC_DEFLATE, "crc": crc, "arrays": arrays_meta}
        if extra:
            blk.update(extra)
        blocks.append(blk)

    g_raw = "\n".join(gene_names).encode("utf-8")
    add_block("gene/name", [{"name": "name", "dtype": "utf8", "shape": [n_genes], "at": 0, "bytes": len(g_raw)}], g_raw)
    if gene_ids is not None:
        gid_raw = "\n".join(gene_ids).encode("utf-8")
        add_block("gene/id", [{"name": "id", "dtype": "utf8", "shape": [n_genes], "at": 0, "bytes": len(gid_raw)}], gid_raw)
    bc_raw = "\n".join(f"cell_{i}" for i in range(n_cells)).encode("utf-8")
    add_block("cell/barcode", [{"name": "barcode", "dtype": "utf8", "shape": [n_cells], "at": 0, "bytes": len(bc_raw)}], bc_raw)

    if coords is not None:
        c32 = np.ascontiguousarray(coords, dtype="<f4")
        c_raw = _shuffle(c32)
        add_block(spatial_block, [{"name": "spatial", "dtype": "f32", "shape": list(c32.shape), "at": 0, "bytes": len(c_raw), "filter": "shuffle"}], c_raw)

    if slices is not None:
        cats = sorted(set(slices))
        cat_idx = {k: i for i, k in enumerate(cats)}
        codes = np.asarray([cat_idx[s] for s in slices], dtype="<u2")
        s_raw = _shuffle(codes)
        add_block("cell/slice", [{"name": "slice", "dtype": "u16", "shape": [n_cells], "at": 0, "bytes": len(s_raw), "filter": "shuffle"}], s_raw, extra={"categories": cats})

    def pack_chunks(mat, axis_len: int, width: int, codec: int) -> dict:
        mid = max(1, axis_len // 2)
        starts = [0, mid, axis_len] if mid < axis_len else [0, axis_len]
        offs, sizes, raws, crcs, vals = [], [], [], [], []
        for a, b in zip(starts[:-1], starts[1:]):
            p0, p1 = int(mat.indptr[a]), int(mat.indptr[b])
            sub_ptr = mat.indptr[a : b + 1] - p0
            raw = _encode_shard(sub_ptr, mat.indices[p0:p1], mat.data[p0:p1], lut_map, width)
            packed = raw if codec == CODEC_NONE else _deflate_raw(raw)
            offs.append(len(data_buf))
            sizes.append(len(packed))
            raws.append(len(raw))
            crcs.append(zlib.crc32(packed) & 0xFFFFFFFF)
            vals.append(p1 - p0)
            data_buf.extend(packed)
        return {"start": starts, "offset": offs, "size": sizes, "raw": raws, "crc": crcs, "values": vals, "index_width": width, "codec": codec}

    c_width = 2 if n_genes < 65535 else 4
    g_width = 2 if n_cells < 65535 else 4
    counts_dir = {
        "dictionary": base64.b64encode(lut.tobytes()).decode("ascii"),
        "cells": pack_chunks(X_csr, n_cells, c_width, cell_codec),
        "genes": pack_chunks(X_csc, n_genes, g_width, CODEC_DEFLATE),
    }

    meta_obj = {"modality": "spatial" if coords is not None else "single-cell", **(meta_extra or {})}
    directory = {"meta": meta_obj, "blocks": blocks, "counts": counts_dir}
    dir_raw = json.dumps(directory, separators=(",", ":")).encode("utf-8")
    dir_packed = _deflate_raw(dir_raw)
    dir_crc = zlib.crc32(dir_packed) & 0xFFFFFFFF
    dir_offset = HEADER_LENGTH
    data_offset = dir_offset + len(dir_packed)
    file_len = data_offset + len(data_buf)

    hdr_wo_crc = struct.pack(
        "<8sHHIQIIIIIIQI",
        MAGIC, VERSION, HEADER_LENGTH, 0, n_cells, n_genes,
        dir_offset, len(dir_packed), len(dir_raw), dir_crc,
        data_offset, file_len, min(file_len, 256 * 1024),
    )
    hdr = hdr_wo_crc + struct.pack("<I", zlib.crc32(hdr_wo_crc) & 0xFFFFFFFF)
    path.write_bytes(hdr + dir_packed + bytes(data_buf))
    return path


def _make_two_domain_tissue(seed: int = 123, n_side: int = 16, n_genes: int = 36):
    rng = np.random.default_rng(seed)
    xs, ys = np.meshgrid(np.arange(n_side, dtype=np.float32), np.arange(n_side, dtype=np.float32))
    coords = np.column_stack([xs.ravel(), ys.ravel()]) + rng.normal(0.0, 0.05, (n_side * n_side, 2)).astype(np.float32)
    left = coords[:, 0] < (n_side / 2.0)
    p0 = np.ones(n_genes); p0[:10] = 6.0; p0 /= p0.sum()
    p1 = np.ones(n_genes); p1[10:20] = 6.0; p1 /= p1.sum()
    rates = 180.0 * np.where(left[:, None], p0[None, :], p1[None, :])
    X = sp.csr_matrix(rng.poisson(rates).astype(np.float32))
    gnames = [f"G{i}" for i in range(n_genes)]
    return X, coords, gnames


def test_pbx_end_to_end_parity_all_entry_points(tmp_path: Path):
    """All SOLSTICE public entry points accept .pbx paths with bit-exact parity to raw arrays."""
    X, coords, gnames = _make_two_domain_tissue(seed=17)
    pbx_path = write_synthetic_pbx(tmp_path / "tissue.pbx", X, coords, gnames)
    assert is_pbx_source(pbx_path)
    assert is_pbx_source(str(pbx_path))
    assert not is_pbx_source(X)

    X_c, c_c, s_c, g_c = load_pbx(pbx_path, force_gene_fallback=False)
    X_g, c_g, _, g_g = load_pbx(pbx_path, force_gene_fallback=True)
    assert s_c is None
    assert (X_c - X).nnz == 0 and (X_g - X).nnz == 0
    assert np.array_equal(c_c, coords.astype(np.float64)) and np.array_equal(c_g, c_c)
    assert list(g_c) == gnames and list(g_g) == gnames

    m_raw = solstice.SOLSTICE(device="cpu", seed=0)
    r_raw = m_raw.fit(X, coords, n_domains=2, gene_names=gnames)
    m_pbx = solstice.SOLSTICE(device="cpu", seed=0)
    r_pbx = m_pbx.fit(pbx_path, n_domains=2)
    m_fp = solstice.SOLSTICE(device="cpu", seed=0)
    r_fp = m_fp.fit_pbx(pbx_path, n_domains=2)
    assert np.array_equal(r_raw.domains, r_pbx.domains)
    assert np.array_equal(r_raw.domains, r_fp.domains)

    X2, c2, _ = _make_two_domain_tissue(seed=29)
    pbx2 = write_synthetic_pbx(tmp_path / "query.pbx", X2, c2, gnames)
    t_raw = m_raw.transform(X2, c2)
    t_pbx = m_pbx.transform(pbx2)
    assert np.array_equal(t_raw.domains, t_pbx.domains)

    sv_raw = m_raw.find_svgs(X, coords=coords, gene_names=gnames)
    sv_pbx = solstice.SOLSTICE(device="cpu", seed=0).find_svgs(pbx_path)
    sv_st = solstice.find_svgs(pbx_path, seed=0)
    assert np.allclose(sv_raw.table["p_val"].to_numpy(), sv_pbx.table["p_val"].to_numpy(), rtol=0.0, atol=1e-12)
    assert np.allclose(sv_raw.table["p_val"].to_numpy(), sv_st.table["p_val"].to_numpy(), rtol=0.0, atol=1e-12)

    lr = [("G0", "G1", ["G2"])]
    cc_raw = m_raw.find_signaling(_normalize_cp10k_log1p(X), lr_pairs=lr)                   # the counts of a file are normalized
    cc_pbx = solstice.SOLSTICE(device="cpu", seed=0).find_signaling(pbx_path, lr_pairs=lr, domains=r_raw.domains)
    cc_st = solstice.find_signaling(pbx_path, domains=r_raw.domains, lr_pairs=lr)
    assert np.allclose(cc_raw.table["p_val"].to_numpy(), cc_pbx.table["p_val"].to_numpy(), rtol=0.0, atol=1e-12)
    assert np.allclose(cc_raw.table["p_val"].to_numpy(), cc_st.table["p_val"].to_numpy(), rtol=0.0, atol=1e-12)
    cc_pos = solstice.find_signaling(pbx_path, lr)
    assert len(cc_pos.table) == len(lr)

    ad = pytest.importorskip("anndata")
    assert ad is not None
    m_ad = solstice.SOLSTICE(device="cpu", seed=0)
    m_ad.fit_anndata(pbx_path, n_domains=2, run_svgs=False)
    assert np.array_equal(m_ad.domain_result_.domains, r_raw.domains)


def test_pbx_multislice_crc_and_missing_spatial_errors(tmp_path: Path):
    """Multi-slice cell/slice matches explicit samples=; corrupt CRC raises PbxError; missing spatial raises ValueError."""
    X1, c1, gnames = _make_two_domain_tissue(seed=41, n_side=12)
    X2, c2, _ = _make_two_domain_tissue(seed=42, n_side=12)
    X_all = sp.vstack([X1, X2]).tocsr()
    c_all = np.vstack([c1, c2])
    sl = ["slice_A"] * len(c1) + ["slice_B"] * len(c2)
    pbx_ms = write_synthetic_pbx(tmp_path / "multislice.pbx", X_all, c_all, gnames, slices=sl)

    r_raw = solstice.SOLSTICE(device="cpu", seed=0).fit(X_all, c_all, n_domains=2, samples=np.asarray(sl))
    r_pbx = solstice.SOLSTICE(device="cpu", seed=0).fit(pbx_ms, n_domains=2)
    assert np.array_equal(r_raw.domains, r_pbx.domains)

    pbx_nosp = write_synthetic_pbx(tmp_path / "scrna.pbx", X1, None, gnames)
    with pytest.raises(ValueError, match="spatial coordinates"):
        solstice.SOLSTICE(device="cpu", seed=0).fit(pbx_nosp)

    # Corrupt directory CRC-32 -> PbxError on default load
    bad_dir = bytearray(pbx_ms.read_bytes())
    bad_dir[HEADER_LENGTH + 4] ^= 0xFF
    bad_dir_path = tmp_path / "corrupt_dir.pbx"
    bad_dir_path.write_bytes(bytes(bad_dir))
    with pytest.raises(PbxError, match="CRC-32"):
        load_pbx(bad_dir_path)

    # Corrupt gene-shard CRC-32 -> PbxError on deflate-raw gene fallback
    bad_gene = bytearray(pbx_ms.read_bytes())
    bad_gene[-5] ^= 0xFF
    bad_gene_path = tmp_path / "corrupt_gene.pbx"
    bad_gene_path.write_bytes(bytes(bad_gene))
    with pytest.raises(PbxError, match="CRC-32"):
        load_pbx(bad_gene_path, force_gene_fallback=True)



def test_pbx_hostile_shard_bounds_and_index_guards_raise_pbx_error(tmp_path):
    """Malformed shard starts, OOB cell/gene indices, int32 overflow gaps, and sizes/escape mismatches raise PbxError cleanly."""
    from solstice._pbx import PbxError, PbxReader, _decode_shard

    def _build_custom(n_cells, n_genes, t_cells, t_genes, payload):
        dic_b64 = base64.b64encode(np.array([0.0, 1.0, 2.0], dtype="<f4").tobytes()).decode("ascii")
        directory = {"meta": {}, "counts": {"dictionary": dic_b64, "cells": t_cells, "genes": t_genes}, "blocks": []}
        dir_raw = json.dumps(directory, separators=(",", ":")).encode("utf-8")
        dir_packed = _deflate_raw(dir_raw)
        dir_crc = zlib.crc32(dir_packed) & 0xFFFFFFFF
        dir_offset = HEADER_LENGTH
        data_offset = dir_offset + len(dir_packed)
        file_len = data_offset + len(payload)
        hdr_wo_crc = struct.pack(
            "<8sHHIQIIIIIIQI",
            MAGIC, VERSION, HEADER_LENGTH, 0, n_cells, n_genes,
            dir_offset, len(dir_packed), len(dir_raw), dir_crc,
            data_offset, file_len, min(file_len, 256 * 1024),
        )
        hdr = hdr_wo_crc + struct.pack("<I", zlib.crc32(hdr_wo_crc) & 0xFFFFFFFF)
        p = tmp_path / f"hostile_{len(list(tmp_path.glob('*.pbx')))}.pbx"
        p.write_bytes(hdr + dir_packed + payload)
        return p

    def _pack_shard(sizes, gaps, codes, width=2, esc_floats=b""):
        dt = np.dtype("<u2") if width == 2 else np.dtype("<u4")
        raw = _shuffle(np.asarray(sizes, dtype="<u4")) + _shuffle(np.asarray(gaps, dtype=dt)) + np.asarray(codes, dtype=np.uint8).tobytes() + esc_floats
        packed = _deflate_raw(raw)
        return packed, len(raw), zlib.crc32(packed) & 0xFFFFFFFF

    lut = np.zeros(256, dtype=np.float32); lut[1] = 1.0
    p_bad_sum, _, _ = _pack_shard([2, 0], [0], [1], width=2)
    with pytest.raises(PbxError, match="sum\\(sizes\\)"):
        _decode_shard(zlib.decompress(p_bad_sum, -15), 2, 1, 2, lut)
    p_bad_esc, _, _ = _pack_shard([1, 0], [0], [255], width=2, esc_floats=b"\x00\x00")
    with pytest.raises(PbxError, match="escape"):
        _decode_shard(zlib.decompress(p_bad_esc, -15), 2, 1, 2, lut)

    pk, rlen, crc = _pack_shard([0] * 8, [], [], width=2)
    t_bad_g = {"start": [0, 8], "offset": [0], "size": [len(pk)], "raw": [rlen], "crc": [crc], "values": [0], "index_width": 2, "codec": CODEC_DEFLATE}
    with PbxReader(_build_custom(64, 16, None, t_bad_g, pk)) as r:
        with pytest.raises(PbxError, match="starts"):
            r.read_counts_csr(force_gene_fallback=True)

    pk2, rlen2, crc2 = _pack_shard([1] + [0] * 15, [999], [1], width=2)
    t_oob_c = {"start": [0, 16], "offset": [0], "size": [len(pk2)], "raw": [rlen2], "crc": [crc2], "values": [1], "index_width": 2, "codec": CODEC_DEFLATE}
    with PbxReader(_build_custom(64, 16, None, t_oob_c, pk2)) as r:
        with pytest.raises(PbxError, match="Out-of-bounds cell index"):
            r.read_counts_csr(force_gene_fallback=True)

    pk3, rlen3, crc3 = _pack_shard([1] + [0] * 15, [0x80000005], [1], width=4)
    t_ovf = {"start": [0, 16], "offset": [0], "size": [len(pk3)], "raw": [rlen3], "crc": [crc3], "values": [1], "index_width": 4, "codec": CODEC_DEFLATE}
    with PbxReader(_build_custom(64, 16, None, t_ovf, pk3)) as r:
        with pytest.raises(PbxError, match="Out-of-bounds cell index"):
            r.read_counts_csr(force_gene_fallback=True)

    pk4, rlen4, crc4 = _pack_shard([1] + [0] * 63, [999], [1], width=2)
    t_oob_g = {"start": [0, 64], "offset": [0], "size": [len(pk4)], "raw": [rlen4], "crc": [crc4], "values": [1], "index_width": 2, "codec": CODEC_DEFLATE}
    with PbxReader(_build_custom(64, 16, t_oob_g, t_oob_c, pk4)) as r:
        with pytest.raises(PbxError, match="Out-of-bounds gene index"):
            r.read_counts_csr()


def test_pbx_stateful_reuse_edge_integrity_new_slide_ensembl_lr_and_cell_xy_anndata(tmp_path):
    """m.fit(A.pbx); m.find_svgs(A.pbx) keeps edge_integrity parity; cross-slide find_svgs/find_signaling use own coords; Ensembl gene/id + symbol lr_pairs and cell/xy work in fit_anndata."""
    rng = np.random.default_rng(8801)
    gx, gy = np.meshgrid(np.arange(12, dtype=np.float32), np.arange(12, dtype=np.float32))
    cA = np.column_stack([gx.ravel(), gy.ravel()])
    cB = cA[rng.permutation(len(cA))]
    X_A = sp.csr_matrix(rng.poisson(np.where(cA[:, :1] < 6, 4.0, 1.0), size=(144, 24)).astype(np.float32))
    X_B = sp.csr_matrix(rng.poisson(np.where(cB[:, :1] < 6, 4.0, 1.0), size=(144, 24)).astype(np.float32))
    gx3, gy3 = np.meshgrid(np.arange(10, dtype=np.float32), np.arange(10, dtype=np.float32))
    cC = np.column_stack([gx3.ravel(), gy3.ravel()])
    X_C = sp.csr_matrix(rng.poisson(np.where(cC[:, :1] < 5, 4.0, 1.0), size=(100, 24)).astype(np.float32))
    gnames = [f"Sym{i}" for i in range(24)]
    gids = [f"ENSMUSG{i:011d}" for i in range(24)]

    pA = write_synthetic_pbx(tmp_path / "A.pbx", X_A, cA, gnames, gene_ids=gids)
    pB = write_synthetic_pbx(tmp_path / "B.pbx", X_B, cB, gnames, gene_ids=gids)
    pC = write_synthetic_pbx(tmp_path / "C.pbx", X_C, cC, gnames, gene_ids=gids)

    m = solstice.SOLSTICE(device="cpu", seed=0); m.fit(pA, n_domains=2)
    m_raw = solstice.SOLSTICE(device="cpu", seed=0); m_raw.fit(X_A, cA, gene_names=gnames, n_domains=2)
    assert np.allclose(m.find_svgs(pA).pvals, m_raw.find_svgs(X_A).pvals, rtol=0.0, atol=1e-12)
    assert np.allclose(m.find_svgs(pB).pvals, solstice.find_svgs(pB, seed=0).pvals, rtol=0.0, atol=1e-12)
    ccB_stateful = m.find_signaling(pB, lr_pairs=[("Sym0", "Sym1", ["Sym2"])])
    ccB_fresh = solstice.SOLSTICE(device="cpu", seed=0).find_signaling(pB, lr_pairs=[("Sym0", "Sym1", ["Sym2"])])
    assert np.allclose(ccB_stateful.table["p_val"].to_numpy(), ccB_fresh.table["p_val"].to_numpy(), rtol=0.0, atol=1e-12)
    assert len(m.find_svgs(pC).pvals) == 24
    assert len(m.find_signaling(pC, lr_pairs=[("Sym0", "Sym1", ["Sym2"])]).table) == 1

    ad = pytest.importorskip("anndata")
    assert ad is not None
    # Ensembl gene/id index + gene-symbol lr_pairs in fit_anndata!
    a_lr = solstice.SOLSTICE(device="cpu", seed=0).fit_anndata(pC, n_domains=2, run_svgs=False, lr_pairs=[("Sym0", "Sym1", ["Sym2"])])
    assert "solstice_ccc" in a_lr.uns and len(a_lr.uns["solstice_ccc"]) == 1
    # cell/xy-only spatial .pbx with meta["coordinates"] == "spatial"!
    pXY = write_synthetic_pbx(tmp_path / "XY.pbx", X_C, cC, gnames, spatial_block="cell/xy", meta_extra={"coordinates": "spatial"})
    a_fit = solstice.SOLSTICE(device="cpu", seed=0).fit_anndata(pXY, n_domains=2, run_svgs=False)
    assert "spatial" in a_fit.obsm and "solstice_domain" in a_fit.obs


def test_pbx_stateful_unsorted_multislice_and_flat3d_reuse(tmp_path):
    """Stateful m.fit(pbx) -> m.find_svgs(pbx) & m.find_signaling(pbx) preserves edge_integrity and fitted domains for unsorted multi-slice and flat-3D .pbx files."""
    rng = np.random.default_rng(9903)
    gx, gy = np.meshgrid(np.arange(12, dtype=np.float32), np.arange(12, dtype=np.float32))
    c1 = np.column_stack([gx.ravel(), gy.ravel()])
    c_ms = np.vstack([c1, c1])
    slices_unsorted = ["S2"] * 144 + ["S1"] * 144
    X_ms = sp.csr_matrix(rng.poisson(np.where(c_ms[:, :1] < 6, 4.0, 1.0), size=(288, 24)).astype(np.float32))
    gnames = [f"G{i}" for i in range(24)]
    p_ms = write_synthetic_pbx(tmp_path / "ms_unsorted.pbx", X_ms, c_ms, gnames, slices=slices_unsorted)

    m_p = solstice.SOLSTICE(device="cpu", seed=0); m_p.fit(p_ms, n_domains=2)
    m_r = solstice.SOLSTICE(device="cpu", seed=0); m_r.fit(X_ms, c_ms, samples=slices_unsorted, gene_names=gnames, n_domains=2)
    assert m_p._matches_fitted_geometry(c_ms, slices_unsorted)
    assert np.array_equal(m_p.find_svgs(p_ms).pvals, m_r.find_svgs(X_ms).pvals)

    m_p3 = solstice.SOLSTICE(device="cpu", seed=0); m_p3.fit(p_ms, n_domains=3)
    m_r3 = solstice.SOLSTICE(device="cpu", seed=0); m_r3.fit(X_ms, c_ms, samples=slices_unsorted, gene_names=gnames, n_domains=3)
    cc_p3 = m_p3.find_signaling(p_ms, lr_pairs=[("G0", "G1", ["G2"])])
    cc_r3 = m_r3.find_signaling(_normalize_cp10k_log1p(X_ms), lr_pairs=[("G0", "G1", ["G2"])])
    assert np.array_equal(cc_p3.table["p_val"].to_numpy(), cc_r3.table["p_val"].to_numpy())

    # Flat-3D (x, y, 0.0) and tilted flat-3D (x, y, x + y) .pbx files!
    for nm, zcol in (("flat3d_z0.pbx", np.zeros((144, 1), dtype=np.float32)), ("flat3d_tilt.pbx", (c1[:, :1] + c1[:, 1:2]).astype(np.float32))):
        c3 = np.hstack([c1, zcol])
        X3 = sp.csr_matrix(rng.poisson(np.where(c1[:, :1] < 6, 4.0, 1.0), size=(144, 24)).astype(np.float32))
        p3 = write_synthetic_pbx(tmp_path / nm, X3, c3, gnames)
        mf_p = solstice.SOLSTICE(device="cpu", seed=0); mf_p.fit(p3, n_domains=2)
        mf_r = solstice.SOLSTICE(device="cpu", seed=0); mf_r.fit(X3, c3, gene_names=gnames, n_domains=2)
        assert mf_p._matches_fitted_geometry(c3, None)
        assert np.array_equal(mf_p.find_svgs(p3).pvals, mf_r.find_svgs(X3).pvals)


def test_pbx_deflate_rfc1951_bomb_guard_and_ccc_shim():
    """Deflate raw_size exceeding the RFC-1951 1032x ceiling raises PbxError immediately, and solstice.ccc shim re-exports signaling."""
    from solstice._pbx import CODEC_DEFLATE, PbxError, _decompress
    from solstice.ccc import CCCResult, find_signaling
    import solstice.signaling as sig_mod
    assert find_signaling is sig_mod.find_signaling and CCCResult is sig_mod.CCCResult
    with pytest.raises(PbxError, match="RFC-1951"):
        _decompress(b"\x03\x00", CODEC_DEFLATE, 10_000_000)
    with pytest.raises(PbxError):
        _decompress(b"", CODEC_DEFLATE, 100)
    with pytest.raises(PbxError):
        _decompress(b"", CODEC_DEFLATE, 0)


def test_pbx_empty_deflate_shard_end_to_end_and_standalone_signaling_parity(tmp_path):
    """Empty deflate shards raise PbxError end-to-end and standalone find_signaling(pbx, lr) matches SOLSTICE."""
    from solstice._pbx import CODEC_DEFLATE, PbxError, PbxReader, _decompress

    for raw_sz in (0, 1, 100, 1032, 1033):
        with pytest.raises(PbxError):
            _decompress(b"", CODEC_DEFLATE, raw_sz)
    with pytest.raises(PbxError):
        _decompress(b"\xff\xff\xff", CODEC_DEFLATE, 10)

    # End-to-end CRC-valid .pbx with size=0, raw=100 deflate gene shard raises PbxError (not zlib.error)
    dic_b64 = base64.b64encode(np.array([0.0, 1.0, 2.0], dtype="<f4").tobytes()).decode("ascii")
    t_empty = {"start": [0, 16], "offset": [0], "size": [0], "raw": [100], "crc": [0], "values": [1], "index_width": 2, "codec": CODEC_DEFLATE}
    directory = {"meta": {}, "counts": {"dictionary": dic_b64, "cells": None, "genes": t_empty}, "blocks": []}
    dir_raw = json.dumps(directory, separators=(",", ":")).encode("utf-8")
    dir_packed = _deflate_raw(dir_raw)
    dir_crc = zlib.crc32(dir_packed) & 0xFFFFFFFF
    dir_offset = HEADER_LENGTH
    data_offset = dir_offset + len(dir_packed)
    file_len = data_offset
    hdr_wo_crc = struct.pack(
        "<8sHHIQIIIIIIQI",
        MAGIC, VERSION, HEADER_LENGTH, 0, 64, 16,
        dir_offset, len(dir_packed), len(dir_raw), dir_crc,
        data_offset, file_len, min(file_len, 256 * 1024),
    )
    p_bad = tmp_path / "empty_deflate_raw100.pbx"
    p_bad.write_bytes(hdr_wo_crc + struct.pack("<I", zlib.crc32(hdr_wo_crc) & 0xFFFFFFFF) + dir_packed)
    with PbxReader(p_bad) as r:
        with pytest.raises(PbxError):
            r.read_counts_csr(force_gene_fallback=True)

    # Standalone positional find_signaling(pbx, lr) & domains=None match SOLSTICE(seed=0).find_signaling(pbx, lr)
    rng = np.random.default_rng(19)
    gx, gy = np.meshgrid(np.arange(12, dtype=float), np.arange(12, dtype=float))
    coords = np.column_stack([gx.ravel(), gy.ravel()])
    X = rng.poisson(2.5, (144, 10)).astype(np.float32)
    X[:72, :3] += rng.poisson(4.0, (72, 3))
    gnames = [f"G{i}" for i in range(10)]
    p_ok = write_synthetic_pbx(tmp_path / "ok.pbx", sp.csr_matrix(X), coords, gnames)
    lr = [("G0", "G1", ["G2"])]
    cc_m = solstice.SOLSTICE(device="cpu", seed=0).find_signaling(p_ok, lr_pairs=lr)
    cc_kw = solstice.find_signaling(p_ok, lr_pairs=lr)
    cc_pos = solstice.find_signaling(p_ok, lr)
    assert np.array_equal(cc_m.table["p_val"].to_numpy(), cc_kw.table["p_val"].to_numpy())
    assert np.array_equal(cc_m.table["p_val"].to_numpy(), cc_pos.table["p_val"].to_numpy())


def test_genes_that_share_a_symbol_keep_apart_and_all_others_their_name(tmp_path):
    rng = np.random.default_rng(3)
    X = sp.csr_matrix(rng.poisson(2.0, (60, 6)).astype(np.float32))
    c = np.column_stack(np.divmod(np.arange(60), 6)).astype(float)
    names, ids = ["TBCE", "ACTB", "TBCE", "", "CD4", "TBCE_ENSG3"], [f"ENSG{i + 1}" for i in range(6)]
    p = write_synthetic_pbx(tmp_path / "twice.pbx", X, c, names, gene_ids=ids)
    found = load_pbx(p)[3]
    assert list(found) == ["TBCE_ENSG1", "ACTB", "TBCE_ENSG3_1", "ENSG4", "CD4", "TBCE_ENSG3"]
    result = solstice.find_signaling(p, lr_pairs=[("ACTB", "CD4")])
    assert len(result.table) == 1
