"""動画ファイルの情報を読む・切る・縮める。"""
from __future__ import annotations

import shutil
import struct
import subprocess
from pathlib import Path

#: スマホの1倍レンズの焦点距離 [mm、35mm 判換算]。3D復元に教える。別々のラリー動画2本で、コートの線から逆算しても
#: 23.6 だった。動画に書いてある値は使わない（1倍で撮っても、超広角の 15 と書いてあることがある）
LENS_MM = 24.0

CONTAINERS = {"moov", "trak", "mdia", "minf", "stbl", "edts"}


def _boxes(data: bytes, start: int, end: int):
    """MP4/MOV の [size][type][payload] を順に返す。"""
    off = start
    while off + 8 <= end:
        size, typ = struct.unpack(">I4s", data[off:off + 8])
        head = 8
        if size == 1:                               # 64bit size
            size = struct.unpack(">Q", data[off + 8:off + 16])[0]
            head = 16
        elif size == 0:                             # 末尾まで
            size = end - off
        if size < head:
            return
        yield typ.decode("latin1"), off + head, off + size
        off += size


def _walk(data: bytes, start: int, end: int, out: list):
    for typ, s, e in _boxes(data, start, end):
        if typ in CONTAINERS:
            _walk(data, s, e, out)
        else:
            out.append((typ, s, e))


def video_info(path: str) -> dict | None:
    """映像トラックの fps・フレーム数・尺・解像度（再生したときの縦横）を返す。"""
    data = Path(path).read_bytes()
    leaves: list = []
    _walk(data, 0, len(data), leaves)

    track, best = {}, None
    for typ, s, e in leaves:
        if typ == "tkhd":
            w = struct.unpack(">I", data[e - 8:e - 4])[0] / 65536
            h = struct.unpack(">I", data[e - 4:e])[0] / 65536
            a, d = struct.unpack(">i", data[e - 44:e - 40])[0], struct.unpack(">i", data[e - 28:e - 24])[0]
            if a == d == 0:                         # スマホの縦撮り。横向きの絵と「90°回す」の印で入っている
                w, h = h, w
            track = {"width": int(w), "height": int(h)}
        elif typ == "mdhd" and track:
            ver = data[s]
            if ver == 1:
                ts, dur = struct.unpack(">IQ", data[s + 20:s + 32])
            else:
                ts, dur = struct.unpack(">II", data[s + 12:s + 20])
            track["timescale"], track["duration"] = ts, dur
        elif typ == "stts" and track:
            n = struct.unpack(">I", data[s + 4:s + 8])[0]
            ent = [struct.unpack(">II", data[s + 8 + i * 8:s + 16 + i * 8])
                   for i in range(n)]
            track["frames"] = sum(c for c, _ in ent)
            track["ticks"] = sum(c * d for c, d in ent)
            track["vfr"] = n > 1
            # 解像度を持つ＝映像トラック。最もフレーム数が多いものを採用。
            if track.get("width") and (best is None
                                       or track["frames"] > best.get("frames", 0)):
                best = dict(track)
            track = {}
    if not best or not best.get("ticks"):
        return None
    best["seconds"] = best["ticks"] / best["timescale"]
    best["fps"] = best["frames"] / best["seconds"]
    return best


def ffmpeg(*args: str) -> bytes:
    """ffmpeg を動かし、標準出力に出たものを返す。"""
    import imageio_ffmpeg
    return subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-v", "error", *args],
                          check=True, capture_output=True).stdout


def copy_video(src: Path, dest: Path, max_width: int) -> None:
    """ページに置く動画を作る。幅が大きすぎるときは縮める。音は残す（オペラは音が本体）。

    4K のまま置くと、表示は 500px 足らずの箱なのにブラウザが 4K を
    デコードし続ける（実際に描画されず真っ黒になった）。
    """
    try:
        ffmpeg("-i", str(src), "-vf", f"scale='min({max_width},iw)':-2", "-c:v", "libx264", "-preset", "fast", "-crf", "20",
               "-pix_fmt", "yuv420p", "-movflags", "+faststart", "-c:a", "aac", "-b:a", "128k", str(dest))
    except Exception as e:
        print(f"⚠️ 縮小できなかったのでそのままコピーします: {e}")
        shutil.copy2(src, dest)
