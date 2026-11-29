import pytest
import torch

from loramux.metadata import StaticBatchMeta, build_meta, expand_cfg, implicit_tiles


def test_cfg_layouts():
    assert expand_cfg([1, 2], [.5, 1.], "concat", True) == ([1, 2, 1, 2], [.5, 1., .5, 1.])
    assert expand_cfg([1, 2], [.5, 1.], "interleaved", True) == ([1, 1, 2, 2], [.5, .5, 1., 1.])
    assert expand_cfg([1], [1.], "concat", False) == ([1], [1.])
    with pytest.raises(ValueError):
        expand_cfg([1], [1.], "zigzag", True)


def test_build_meta_cfg_rows():
    m = build_meta([3, -1], [0.5, 1.], 16, cfg=True, layout="interleaved")
    assert m.slot_id.tolist() == [3, 3, -1, -1]
    assert m.scale.tolist() == [0.5, 0.5, 1.0, 1.0]
    assert m.seg_start.tolist() == [0, 16, 32, 48] and m.seg_len.tolist() == [16] * 4
    assert m.max_seg_len == 16 and m.total_tokens == 64 and m.nseg == 4
    m = build_meta([3, -1], [0.5, 1.], 16, cfg=True, layout="concat")
    assert m.slot_id.tolist() == [3, -1, 3, -1]


def test_all_base_no_lora():
    m = build_meta([-1, -1], [1., 1.], 100)
    assert not m.any_lora
    assert not build_meta([2], [0.0], 10).any_lora        # strength 0 is the base model
    assert build_meta([2], [0.3], 10).any_lora


def test_variable_segments_and_dtypes():
    m = build_meta([0, 1, -1], [1., 1., 1.], 0, seg_len=[130, 64, 5])
    assert m.seg_start.tolist() == [0, 130, 194]
    assert m.max_seg_len == 130 and m.total_tokens == 199
    assert m.seg_start.dtype == m.seg_len.dtype == m.slot_id.dtype == torch.int32
    assert m.scale.dtype == torch.float32
    with pytest.raises(ValueError):
        build_meta([0, 1], [1., 1.], 0, seg_len=[3])


def test_implicit_tiles_cover_segments_exactly():
    tiles = implicit_tiles([130, 64, 5], 64)
    assert [t[0] for t in tiles] == [0, 0, 0, 1, 2]
    assert [t[1] for t in tiles] == [0, 64, 128, 130, 194]
    assert [t[2] for t in tiles] == [64, 128, 130, 194, 199]
    covered = [r for _, a, b in tiles for r in range(a, b)]
    assert covered == list(range(199))


def test_empty_batch():
    m = build_meta([], [], 10)
    assert m.nseg == 0 and not m.any_lora and m.max_seg_len == 0


def test_static_meta_pads_with_base_rows():
    sm = StaticBatchMeta(capacity=4, tokens_per_row=8, device="cpu")
    buf_ptr = sm.meta.slot_id.data_ptr()
    m = sm.update([2], [0.5], cfg=True)
    assert m is sm.meta and m.slot_id.data_ptr() == buf_ptr       # same buffers every step
    assert m.slot_id.tolist() == [2, 2, -1, -1]
    assert m.seg_len.tolist() == [8] * 4 and m.seg_start.tolist() == [0, 8, 16, 24]
    assert m.any_lora and m.total_tokens == 32
    with pytest.raises(ValueError):
        sm.update([1, 2, 3], [1., 1., 1.], cfg=True)
