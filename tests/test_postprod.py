from __future__ import annotations

import json
from pathlib import Path
import shutil
import subprocess
import xml.etree.ElementTree as ET

import pytest

from qwen_colab.postprod import (
    _build_pro_filtergraph,
    build_fcpxml_timeline,
    build_srt_subtitles,
    format_srt_timestamp,
    merge_cinema_clips_pro,
    probe_clip_duration,
)

HAS_FFMPEG = bool(shutil.which("ffmpeg") and shutil.which("ffprobe"))


def _make_synthetic_clip(
    dest: Path,
    *,
    duration: float = 2.0,
    width: int = 320,
    height: int = 416,
    fps: int = 24,
    color: str = "navy",
    with_audio: bool = True,
    freq: int = 440,
    volume: float = 0.3,
    audio_rate: int = 44100,
    mono: bool = False,
) -> Path:
    ffmpeg_bin = shutil.which("ffmpeg")
    assert ffmpeg_bin, "ffmpeg is required for media tests"

    cmd = [
        ffmpeg_bin,
        "-y",
        "-f",
        "lavfi",
        "-i",
        f"color=c={color}:s={width}x{height}:r={fps}:d={duration}",
    ]
    if with_audio:
        layout = "mono" if mono else "stereo"
        cmd.extend(
            [
                "-f",
                "lavfi",
                "-i",
                f"sine=frequency={freq}:sample_rate={audio_rate}:duration={duration}",
                "-af",
                f"volume={volume},aformat=channel_layouts={layout}",
            ]
        )
    cmd.extend(
        [
            "-c:v",
            "libx264",
            "-preset",
            "ultrafast",
            "-pix_fmt",
            "yuv420p",
            "-t",
            f"{duration:.3f}",
        ]
    )
    if with_audio:
        cmd.extend(["-c:a", "aac", "-b:a", "96k"])
    else:
        cmd.append("-an")
    cmd.append(str(dest))

    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    assert proc.returncode == 0, f"failed to synthesize test clip: {proc.stderr[-400:]}"
    assert dest.is_file() and dest.stat().st_size > 0
    return dest


def _ffprobe_streams(mp4_path: Path) -> dict:
    ffprobe_bin = shutil.which("ffprobe")
    assert ffprobe_bin
    proc = subprocess.run(
        [
            ffprobe_bin,
            "-v",
            "error",
            "-show_entries",
            "format=duration:stream=codec_type,codec_name,width,height,pix_fmt,channels,sample_rate,duration",
            "-of",
            "json",
            str(mp4_path),
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    return json.loads(proc.stdout)


def test_format_srt_timestamp_standard_and_edge_cases():
    assert format_srt_timestamp(0.0) == "00:00:00,000"
    assert format_srt_timestamp(-3.5) == "00:00:00,000"
    assert format_srt_timestamp(float("nan")) == "00:00:00,000"
    assert format_srt_timestamp(float("inf")) == "00:00:00,000"
    assert format_srt_timestamp(1.234) == "00:00:01,234"
    assert format_srt_timestamp(65.5) == "00:01:05,500"
    assert format_srt_timestamp(3661.005) == "01:01:01,005"
    # Verify millisecond carry never emits ",1000".
    assert format_srt_timestamp(59.9999) == "00:01:00,000"
    assert format_srt_timestamp(3599.9999) == "01:00:00,000"


def test_probe_clip_duration_fallback_on_missing_or_corrupt(tmp_path: Path):
    assert probe_clip_duration(tmp_path / "does_not_exist.mp4") == 5.0
    bad = tmp_path / "corrupt.mp4"
    bad.write_bytes(b"not a real mp4")
    assert probe_clip_duration(bad) == 5.0


def test_build_srt_subtitles_handles_xfade_overlap_clamping_speakers_and_empty_skips():
    clips_meta = [
        {
            "path": "/tmp/shot_01.mp4",
            "shot_id": "cin_0001",
            "duration": 4.0,
            "location_id": "loc_hall",
            "same_scene_as_prev": False,
            "speaker": "沈砚",
            "dialogue": "雨停之前不要出门。",
            "excerpt": "雨夜长廊。",
        },
        {
            # Same scene -> 0s overlap; speaker already prefixed with full-width colon.
            "path": "/tmp/shot_02.mp4",
            "shot_id": "cin_0002",
            "duration": 3.0,
            "location_id": "loc_hall",
            "same_scene_as_prev": True,
            "speaker": "苏晚",
            "dialogue": "苏晚：我听见了。",
            "excerpt": "她握紧伞柄。",
        },
        {
            # Cross-scene -> 0.35s overlap; empty dialogue & excerpt -> skipped cleanly.
            "path": "/tmp/shot_03.mp4",
            "shot_id": "cin_0003",
            "duration": 2.0,
            "location_id": "loc_dock",
            "same_scene_as_prev": False,
            "speaker": "",
            "dialogue": "",
            "excerpt": "",
        },
        {
            # Cross-scene with short clip (1.0s) -> overlap clamped to 25% of 1.0s = 0.25s.
            "path": "/tmp/shot_04.mp4",
            "shot_id": "cin_0004",
            "duration": 1.0,
            "location_id": "loc_ship",
            "same_scene_as_prev": True,  # location_id changed -> treated as scene change!
            "speaker": "",
            "dialogue": "",
            "excerpt": "汽笛在浓雾里响起。",
        },
    ]

    srt = build_srt_subtitles(clips_meta, transition_sec=0.35)
    blocks = [b.strip() for b in srt.strip().split("\n\n")]
    assert len(blocks) == 3

    # Cue 1: 0.0 -> 4.0 (next clip is same-scene, starts at 4.0)
    assert blocks[0] == "1\n00:00:00,000 --> 00:00:04,000\n沈砚: 雨停之前不要出门。"
    # Cue 2: starts at 4.0; next clip (cross-scene, overlap 0.35) starts at 6.65 -> cue trimmed cleanly to 6.65
    assert blocks[1] == "2\n00:00:04,000 --> 00:00:06,650\n苏晚：我听见了。"
    # Shot 3 runs 6.65 -> 8.65 (skipped because empty).
    # Shot 4 cross-scene with 1.0s duration -> clamped overlap 0.25 -> starts at 8.40, ends at 9.40.
    assert blocks[2] == "3\n00:00:08,400 --> 00:00:09,400\n汽笛在浓雾里响起。"


def test_build_fcpxml_timeline_is_valid_v1_9_xml_with_file_uris_and_markers(tmp_path: Path):
    clips_meta = [
        {
            "path": tmp_path / "cin_0001.mp4",
            "shot_id": "cin_0001",
            "duration": 2.5,
            "location_id": "loc_study",
            "same_scene_as_prev": False,
            "speaker": "林深",
            "dialogue": "暗号是 <雾港 & 钟声>。",
            "excerpt": "台灯下的旧地图。",
        },
        {
            "path": tmp_path / "cin_0002.mp4",
            "shot_id": "cin_0002",
            "duration": 3.0,
            "location_id": "loc_study",
            "same_scene_as_prev": True,
            "speaker": "",
            "dialogue": "",
            "excerpt": "指针停在三点。",
        },
    ]

    xml_text = build_fcpxml_timeline(
        "雾港 <序章> & 夜航",
        clips_meta,
        width=640,
        height=832,
        fps=24.0,
    )
    root = ET.fromstring(xml_text)
    assert root.tag == "fcpxml"
    assert root.attrib["version"] == "1.9"

    resources = root.find("resources")
    assert resources is not None
    fmt = resources.find("format")
    assert fmt is not None
    assert fmt.attrib["width"] == "640"
    assert fmt.attrib["height"] == "832"
    assert fmt.attrib["frameDuration"] == "1/24s"

    assets = resources.findall("asset")
    assert len(assets) == 2
    for asset in assets:
        assert asset.attrib["src"].startswith("file://")
        media_rep = asset.find("media-rep")
        assert media_rep is not None
        assert media_rep.attrib["src"].startswith("file://")

    spine = root.find("./library/event/project/sequence/spine")
    assert spine is not None
    asset_clips = spine.findall("asset-clip")
    assert len(asset_clips) == 2
    assert asset_clips[0].attrib["offset"] == "0s"
    assert asset_clips[0].attrib["duration"] == "60/24s"
    assert asset_clips[1].attrib["offset"] == "60/24s"
    assert asset_clips[1].attrib["duration"] == "72/24s"

    m0 = asset_clips[0].find("marker")
    m1 = asset_clips[1].find("marker")
    assert m0 is not None and m1 is not None
    assert "loc_study" in m0.attrib["note"]
    assert "雾港 & 钟声" in m0.attrib["note"]
    assert "cut=same_scene" in m1.attrib["note"]
    assert "指针停在三点" in m1.attrib["note"]


def test_pro_filtergraph_structure_matches_scene_rules():
    clips = [
        {"path": Path("/tmp/a.mp4"), "shot_id": "s1", "duration": 2.0, "location_id": "L1", "same_scene_as_prev": False, "has_audio": True},
        {"path": Path("/tmp/b.mp4"), "shot_id": "s2", "duration": 2.0, "location_id": "L1", "same_scene_as_prev": True, "has_audio": False},
        {"path": Path("/tmp/c.mp4"), "shot_id": "s3", "duration": 2.0, "location_id": "L2", "same_scene_as_prev": False, "has_audio": True},
    ]
    fg, v_map, a_map = _build_pro_filtergraph(
        clips,
        width=640,
        height=832,
        fps_str="24",
        transition_sec=0.35,
        normalize_audio=True,
        burn_srt_path=None,
    )
    assert v_map == "[vout]"
    assert a_map == "[am2]"
    # Missing-audio clip gets anullsrc; audible clips get EBU R128 loudnorm.
    assert "anullsrc=r=44100:cl=stereo" in fg
    assert "loudnorm=I=-16:TP=-1.5:LRA=11" in fg
    # Shot 1 -> Shot 2 (same scene): hard video cut via concat, no xfade.
    assert "[v0][v1]concat=n=2:v=1:a=0" in fg
    # Shot 2 -> Shot 3 (scene change): fadeblack xfade at offset 4.0 - 0.35 = 3.65 + acrossfade.
    assert "xfade=transition=fadeblack:duration=0.350000:offset=3.650000" in fg
    assert "acrossfade=d=0.350000" in fg


@pytest.mark.skipif(not HAS_FFMPEG, reason="ffmpeg/ffprobe not installed")
def test_merge_cinema_clips_pro_single_clip_and_probing(tmp_path: Path):
    c1 = _make_synthetic_clip(tmp_path / "shot1.mp4", duration=1.8, width=320, height=416, color="teal", with_audio=True)
    probed = probe_clip_duration(c1)
    assert abs(probed - 1.8) < 0.15

    out_mp4 = tmp_path / "out" / "single_movie.mp4"
    res = merge_cinema_clips_pro(
        [
            {
                "path": c1,
                "shot_id": "cin_0001",
                "duration": 0.0,  # forces probe
                "location_id": "loc_1",
                "same_scene_as_prev": False,
                "speaker": "林深",
                "dialogue": "出发。",
                "excerpt": "雾气弥漫。",
            }
        ],
        out_mp4,
        title="单镜测试",
        width=320,
        height=416,
        fps=24.0,
        normalize_audio=True,
    )

    assert res["mp4_path"] == out_mp4
    assert res["srt_path"] == out_mp4.with_suffix(".srt")
    assert res["fcpxml_path"] == out_mp4.with_suffix(".fcpxml")
    assert res["clip_count"] == 1
    assert res["used_pro_filter"] is False
    assert abs(res["total_duration"] - 1.8) < 0.25

    assert out_mp4.is_file() and out_mp4.stat().st_size > 0
    assert res["srt_path"].is_file() and "林深: 出发。" in res["srt_path"].read_text(encoding="utf-8")
    fcpxml_root = ET.fromstring(res["fcpxml_path"].read_text(encoding="utf-8"))
    assert fcpxml_root.tag == "fcpxml"

    info = _ffprobe_streams(out_mp4)
    v_streams = [s for s in info["streams"] if s["codec_type"] == "video"]
    a_streams = [s for s in info["streams"] if s["codec_type"] == "audio"]
    assert len(v_streams) == 1
    assert len(a_streams) == 1
    assert v_streams[0]["width"] == 320 and v_streams[0]["height"] == 416
    assert v_streams[0]["pix_fmt"] == "yuv420p"
    assert a_streams[0]["channels"] == 2
    assert int(a_streams[0]["sample_rate"]) == 44100


@pytest.mark.skipif(not HAS_FFMPEG, reason="ffmpeg/ffprobe not installed")
def test_merge_cinema_clips_pro_multi_clip_mixed_scene_missing_audio_loudnorm_and_burn_resilience(tmp_path: Path):
    # Heterogeneous inputs: different dimensions, fps, loud stereo, MISSING audio, quiet mono.
    c1 = _make_synthetic_clip(
        tmp_path / "c1.mp4", duration=2.0, width=320, height=416, fps=24, color="navy", with_audio=True, freq=440, volume=0.7, audio_rate=48000
    )
    c2 = _make_synthetic_clip(
        tmp_path / "c2.mp4", duration=2.0, width=240, height=320, fps=16, color="maroon", with_audio=False
    )
    c3 = _make_synthetic_clip(
        tmp_path / "c3.mp4", duration=2.0, width=320, height=416, fps=30, color="darkgreen", with_audio=True, freq=660, volume=0.08, audio_rate=22050, mono=True
    )

    clips_meta = [
        {
            "path": c1,
            "shot_id": "cin_0001",
            "duration": 0.0,
            "location_id": "loc_courtyard",
            "same_scene_as_prev": False,
            "speaker": "沈砚",
            "dialogue": "第一句台词。",
            "excerpt": "庭院微雨。",
        },
        {
            # Same physical scene + missing audio stream!
            "path": c2,
            "shot_id": "cin_0002",
            "duration": 0.0,
            "location_id": "loc_courtyard",
            "same_scene_as_prev": True,
            "speaker": "",
            "dialogue": "",
            "excerpt": "他沉默着转身。",
        },
        {
            # Cross-scene -> smooth fadeblack xfade (0.35s) + acrossfade!
            "path": c3,
            "shot_id": "cin_0003",
            "duration": 0.0,
            "location_id": "loc_harbor",
            "same_scene_as_prev": False,
            "speaker": "苏晚",
            "dialogue": "船已经靠岸了。",
            "excerpt": "港口灯火。",
        },
    ]

    out_mp4 = tmp_path / "cinema_pro.mp4"
    res = merge_cinema_clips_pro(
        clips_meta,
        out_mp4,
        title="雾港短剧",
        width=320,
        height=416,
        fps=24.0,
        transition_sec=0.35,
        normalize_audio=True,
        burn_subtitles=True,  # must gracefully succeed even if ffmpeg lacks libass
    )

    assert res["used_pro_filter"] is True
    assert res["clip_count"] == 3
    assert out_mp4.is_file() and out_mp4.stat().st_size > 0
    assert res["srt_path"].is_file()
    assert res["fcpxml_path"].is_file()

    # Expected duration: 2.0 + 2.0 (same-scene 0s overlap) + 2.0 - 0.35 (cross-scene fadeblack) = 5.65s
    assert abs(res["total_duration"] - 5.65) < 0.25

    # Validate output MP4 streams via ffprobe (video + audio both present, matched & synchronized)
    info = _ffprobe_streams(out_mp4)
    v_streams = [s for s in info["streams"] if s["codec_type"] == "video"]
    a_streams = [s for s in info["streams"] if s["codec_type"] == "audio"]
    assert len(v_streams) == 1
    assert len(a_streams) == 1
    assert v_streams[0]["codec_name"] == "h264"
    assert v_streams[0]["width"] == 320 and v_streams[0]["height"] == 416
    assert v_streams[0]["pix_fmt"] == "yuv420p"
    assert a_streams[0]["codec_name"] == "aac"
    assert a_streams[0]["channels"] == 2
    assert int(a_streams[0]["sample_rate"]) == 44100

    v_dur = float(v_streams[0]["duration"])
    a_dur = float(a_streams[0]["duration"])
    assert abs(v_dur - 5.65) < 0.25
    assert abs(a_dur - v_dur) < 0.20

    # Companion SRT reflects the cross-scene 0.35s shift on shot 3 (~3.65s start).
    srt_text = res["srt_path"].read_text(encoding="utf-8")
    assert "沈砚: 第一句台词。" in srt_text
    assert "他沉默着转身。" in srt_text
    assert "苏晚: 船已经靠岸了。" in srt_text
    assert "00:00:03,650 -->" in srt_text or "00:00:03,6" in srt_text

    # Companion FCPXML parses cleanly with 3 assets and 3 asset-clips.
    root = ET.fromstring(res["fcpxml_path"].read_text(encoding="utf-8"))
    assert len(root.findall("./resources/asset")) == 3
    assert len(root.findall("./library/event/project/sequence/spine/asset-clip")) == 3


@pytest.mark.skipif(not HAS_FFMPEG, reason="ffmpeg/ffprobe not installed")
def test_merge_cinema_clips_pro_short_clip_fallback_still_emits_all_outputs(tmp_path: Path):
    # Clips shorter than 1.2s trigger clean normalized fallback instead of xfade.
    c1 = _make_synthetic_clip(tmp_path / "short1.mp4", duration=0.8, width=320, height=416, with_audio=False)
    c2 = _make_synthetic_clip(tmp_path / "short2.mp4", duration=0.8, width=320, height=416, with_audio=True)

    out_mp4 = tmp_path / "short_movie.mp4"
    res = merge_cinema_clips_pro(
        [
            {"path": c1, "shot_id": "s1", "location_id": "L1", "same_scene_as_prev": False, "excerpt": "一闪而过。"},
            {"path": c2, "shot_id": "s2", "location_id": "L2", "same_scene_as_prev": False, "excerpt": "尾声。"},
        ],
        out_mp4,
        title="短片回退",
        width=320,
        height=416,
        fps=24.0,
    )

    assert res["used_pro_filter"] is False
    assert res["clip_count"] == 2
    assert out_mp4.is_file() and out_mp4.stat().st_size > 0
    assert res["srt_path"].is_file()
    assert res["fcpxml_path"].is_file()
    assert abs(res["total_duration"] - 1.6) < 0.25

    info = _ffprobe_streams(out_mp4)
    assert len([s for s in info["streams"] if s["codec_type"] == "video"]) == 1
    assert len([s for s in info["streams"] if s["codec_type"] == "audio"]) == 1
    assert sorted(p.name for p in out_mp4.parent.iterdir() if p.name.startswith(".")) == []


@pytest.mark.skipif(not HAS_FFMPEG, reason="ffmpeg/ffprobe not installed")
def test_merge_cinema_clips_pro_alternating_xfade_concat_xfade_and_silent_audio_stream(tmp_path: Path):
    """Verify xfade -> concat -> xfade chaining, silent PCM audio + loudnorm, and odd dimensions."""
    c1 = _make_synthetic_clip(tmp_path / "a1.mp4", duration=2.0, width=320, height=416, color="red", with_audio=True, volume=0.0)
    c2 = _make_synthetic_clip(tmp_path / "a2.mp4", duration=2.0, width=320, height=416, color="blue", with_audio=False)
    c3 = _make_synthetic_clip(tmp_path / "a3.mp4", duration=2.0, width=320, height=416, color="green", with_audio=False)
    c4 = _make_synthetic_clip(tmp_path / "a4.mp4", duration=2.0, width=320, height=416, color="yellow", with_audio=True, volume=0.4)

    out_mp4 = tmp_path / "out_alt" / "alt.mp4"
    res = merge_cinema_clips_pro(
        [
            {"path": c1, "shot_id": "s1", "location_id": "L1", "same_scene_as_prev": False, "excerpt": "一"},
            {"path": c2, "shot_id": "s2", "location_id": "L2", "same_scene_as_prev": False, "excerpt": "二"},  # xfade (-0.35)
            {"path": c3, "shot_id": "s3", "location_id": "L2", "same_scene_as_prev": True, "excerpt": "三"},   # concat (0)
            {"path": c4, "shot_id": "s4", "location_id": "L3", "same_scene_as_prev": False, "excerpt": "四"},  # xfade (-0.35)
        ],
        out_mp4,
        title="交替转场测试",
        width=321,  # odd dimensions must be safely clamped to even (320x416)
        height=417,
        fps=24.0,
        transition_sec=0.35,
        normalize_audio=True,
    )

    assert res["used_pro_filter"] is True
    assert res["clip_count"] == 4
    # Expected: 8.0 - 0.35 - 0.35 = 7.30s
    assert abs(res["total_duration"] - 7.30) < 0.25

    info = _ffprobe_streams(out_mp4)
    v_stream = next(s for s in info["streams"] if s["codec_type"] == "video")
    a_stream = next(s for s in info["streams"] if s["codec_type"] == "audio")
    assert v_stream["width"] == 320 and v_stream["height"] == 416
    assert abs(float(v_stream["duration"]) - float(a_stream["duration"])) < 0.20
    assert sorted(p.name for p in out_mp4.parent.iterdir()) == ["alt.fcpxml", "alt.mp4", "alt.srt"]


@pytest.mark.skipif(not HAS_FFMPEG, reason="ffmpeg/ffprobe not installed")
def test_merge_cinema_clips_pro_recovers_if_subtitle_burn_fails_at_runtime(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    """Even if ffmpeg claims subtitles support and fails at runtime, pro xfade render still succeeds."""
    from qwen_colab import postprod

    c1 = _make_synthetic_clip(tmp_path / "b1.mp4", duration=1.6, width=320, height=416, with_audio=True)
    c2 = _make_synthetic_clip(tmp_path / "b2.mp4", duration=1.6, width=320, height=416, with_audio=True)

    real_supports = postprod._ffmpeg_supports_filter
    monkeypatch.setattr(
        postprod,
        "_ffmpeg_supports_filter",
        lambda bin_path, name: True if name == "subtitles" else real_supports(bin_path, name),
    )

    out_mp4 = tmp_path / "burn_fallback.mp4"
    res = merge_cinema_clips_pro(
        [
            {"path": c1, "shot_id": "s1", "location_id": "L1", "same_scene_as_prev": False, "dialogue": "你好"},
            {"path": c2, "shot_id": "s2", "location_id": "L2", "same_scene_as_prev": False, "dialogue": "再见"},
        ],
        out_mp4,
        title="字幕回退",
        width=320,
        height=416,
        burn_subtitles=True,
    )

    assert res["used_pro_filter"] is True
    assert out_mp4.is_file() and out_mp4.stat().st_size > 0
    assert res["srt_path"].is_file() and "你好" in res["srt_path"].read_text(encoding="utf-8")


@pytest.mark.skipif(not HAS_FFMPEG, reason="ffmpeg/ffprobe not installed")
def test_merge_cinema_clips_pro_falls_back_and_resyncs_srt_if_pro_graph_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    from qwen_colab import postprod

    c1 = _make_synthetic_clip(tmp_path / "f1.mp4", duration=2.0, width=320, height=416, with_audio=True)
    c2 = _make_synthetic_clip(tmp_path / "f2.mp4", duration=2.0, width=320, height=416, with_audio=True)

    real_encode = postprod._run_ffmpeg_encode

    def fail_on_xfade(ffmpeg_bin, input_paths, filter_complex, v_map, a_map, tmp_out):
        if "xfade=" in filter_complex:
            return False, "simulated xfade failure"
        return real_encode(ffmpeg_bin, input_paths, filter_complex, v_map, a_map, tmp_out)

    monkeypatch.setattr(postprod, "_run_ffmpeg_encode", fail_on_xfade)

    out_mp4 = tmp_path / "fallback_resync.mp4"
    res = merge_cinema_clips_pro(
        [
            {"path": c1, "shot_id": "s1", "location_id": "L1", "same_scene_as_prev": False, "dialogue": "第一场"},
            {"path": c2, "shot_id": "s2", "location_id": "L2", "same_scene_as_prev": False, "dialogue": "第二场"},
        ],
        out_mp4,
        width=320,
        height=416,
        transition_sec=0.35,
    )

    assert res["used_pro_filter"] is False
    assert out_mp4.is_file() and out_mp4.stat().st_size > 0
    assert abs(res["total_duration"] - 4.0) < 0.25
    # SRT must have been re-synced to 0s overlap (~00:00:02,000 start for clip 2, not 00:00:01,650).
    srt_text = res["srt_path"].read_text(encoding="utf-8")
    assert "00:00:01,650" not in srt_text
    assert "00:00:02," in srt_text


def test_merge_cinema_clips_pro_rejects_empty_clips(tmp_path: Path):
    with pytest.raises(ValueError):
        merge_cinema_clips_pro([], tmp_path / "empty.mp4")


@pytest.mark.skipif(not HAS_FFMPEG, reason="ffmpeg/ffprobe not installed")
def test_build_srt_subtitles_probes_duration_when_non_positive(tmp_path: Path):
    c1 = _make_synthetic_clip(tmp_path / "p1.mp4", duration=1.5, width=160, height=160, with_audio=False)
    srt = build_srt_subtitles(
        [
            {"path": c1, "shot_id": "s1", "duration": 0.0, "dialogue": "探针测试", "speaker": "旁白"},
        ]
    )
    assert "旁白: 探针测试" in srt
    assert "00:00:00,000 --> 00:00:01,5" in srt or "00:00:00,000 --> 00:00:01,4" in srt

