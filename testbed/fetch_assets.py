"""Download the free (CC0) assets for the 44 m site (`--course realsite`) into assets/raw/ and convert them into
assets/. Every asset is listed with its source, license and author in ASSETS.md. Run from the repository root:

    python -m testbed.fetch_assets            # download what is missing, then convert everything
    python -m testbed.fetch_assets --convert  # convert only (no network)

Sources: Poly Haven (https://polyhaven.com, all assets CC0, public API at https://api.polyhaven.com).
  * textures: diffuse (1024 px), normal (OpenGL convention) and roughness (512 px) maps, saved as PNG
    (MuJoCo 3.17 only reads PNG);
  * sky: one outdoor HDRI. Its tone-mapped JPG is turned into a 6-face cube map for MuJoCo's skybox; the .hdr file
    is kept for image-based lighting in the Filament renderer;
  * models: glTF files, converted here to OBJ (Z up, metres) plus PNG textures and a manifest.json per model.
    No Blender needed: a small glTF reader below handles Poly Haven's files.
Downloaded files are only read as images, JSON and binary buffers (no code from them is run).
"""
import argparse
import hashlib
import json
import struct
import sys
import time
import urllib.request
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "assets" / "raw"
OUT = ROOT / "assets"
API = "https://api.polyhaven.com"
UA = {"User-Agent": "foresite-testbed-asset-fetch/1.0"}

# our name -> Poly Haven texture id
TEXTURES = {
    "concrete_slab": "concrete_floor_worn_001",     # ground floor slab, corridor, staging
    "concrete_apron": "brushed_concrete",           # outdoor apron
    "plywood": "plywood",                           # ramp, formwork
    "osb": "oriented_strand_board",                 # site boards, hoarding
    "dirt": "dirt",                                 # compacted dirt entrance road
    "gravel": "bicolour_gravel",                    # ground around the building
    "galvanized": "corrugated_iron_02",             # galvanized steel (scaffold boards, sheets)
    "rusty_steel": "rusty_metal_04",                # weathered steel
    "rust": "rust_coarse_01",                       # rebar
    "container": "container_side",                  # site container walls
    "lumber": "brown_planks_05",                    # lumber stacks, pallets
    "rebar_concrete": "rebar_reinforced_concrete",  # column ends
    "asphalt": "asphalt_02",                        # road outside the gate
}
HDRI = "construction_yard"
# our name -> Poly Haven model id
MODELS = {
    "road_barrier": "concrete_road_barrier",
    "chainlink_fence": "modular_chainlink_fence",
    "wet_floor_sign": "WetFloorSign_01",
    "cement_bag": "cement_bag",
    "wooden_crate": "wooden_crate_01",
    "barrel": "Barrel_01",
    "ladder": "ladder_sectioned_01",
    "generator": "portable_generator",
    "toolbox": "metal_toolbox",
    "sledgehammer": "sledgehammer_01",
    "propane_tank": "propane_tank",
}
DIFF_PX, AUX_PX, SKY_PX = 1024, 512, 1024


# ------------------------------------------------------------------ download
def get_json(url):
    for k in range(4):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=60) as r:
                return json.loads(r.read().decode("utf-8"))
        except Exception as e:          # noqa: BLE001
            if k == 3:
                raise
            print("  retry", url, e)
            time.sleep(2 + 3 * k)


def download(url, dst: Path, md5=None):
    if dst.exists() and (md5 is None or hashlib.md5(dst.read_bytes()).hexdigest() == md5):
        return dst
    dst.parent.mkdir(parents=True, exist_ok=True)
    for k in range(4):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=120) as r:
                data = r.read()
            if md5 and hashlib.md5(data).hexdigest() != md5:
                raise IOError("md5 mismatch")
            dst.write_bytes(data)
            print(f"  got {dst.relative_to(ROOT)} ({len(data) / 1e6:.1f} MB)")
            return dst
        except Exception as e:          # noqa: BLE001
            if k == 3:
                raise
            print("  retry", url, e)
            time.sleep(2 + 3 * k)


def fetch_all():
    meta = {"textures": {}, "hdri": {}, "models": {}}
    for name, pid in TEXTURES.items():
        files, info = get_json(f"{API}/files/{pid}"), get_json(f"{API}/info/{pid}")
        d = RAW / "polyhaven" / "textures" / pid
        got = {}
        for mp in ("Diffuse", "nor_gl", "Rough"):
            f = files[mp]["1k"]["jpg"]
            got[mp] = str(download(f["url"], d / Path(f["url"]).name, f.get("md5")).relative_to(ROOT))
        meta["textures"][name] = dict(id=pid, name=info.get("name"), authors=list(info.get("authors", {})), files=got,
                                      url=f"https://polyhaven.com/a/{pid}")
    files, info = get_json(f"{API}/files/{HDRI}"), get_json(f"{API}/info/{HDRI}")
    d = RAW / "polyhaven" / "hdri" / HDRI
    h = files["hdri"]["2k"]["hdr"]
    hdr = download(h["url"], d / Path(h["url"]).name, h.get("md5"))
    tm = download(files["tonemapped"]["url"], d / f"{HDRI}_tonemapped.jpg")
    meta["hdri"] = dict(id=HDRI, name=info.get("name"), authors=list(info.get("authors", {})),
                        files=dict(hdr=str(hdr.relative_to(ROOT)), tonemapped=str(tm.relative_to(ROOT))),
                        url=f"https://polyhaven.com/a/{HDRI}")
    for name, pid in MODELS.items():
        files, info = get_json(f"{API}/files/{pid}"), get_json(f"{API}/info/{pid}")
        g = files["gltf"]["1k"]["gltf"]
        d = RAW / "polyhaven" / "models" / pid
        main = download(g["url"], d / Path(g["url"]).name, g.get("md5"))
        for rel, f in g.get("include", {}).items():
            download(f["url"], d / rel, f.get("md5"))
        meta["models"][name] = dict(id=pid, name=info.get("name"), authors=list(info.get("authors", {})),
                                    gltf=str(main.relative_to(ROOT)), url=f"https://polyhaven.com/a/{pid}",
                                    dimensions_mm=info.get("dimensions"))
    (RAW / "polyhaven" / "meta.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
    return meta


# ------------------------------------------------------------------ textures and sky
def save_png(src, dst, px, mode="RGB"):
    im = Image.open(src).convert(mode)
    if max(im.size) > px:
        im = im.resize((px, px * im.size[1] // im.size[0]), Image.LANCZOS)
    dst.parent.mkdir(parents=True, exist_ok=True)
    im.save(dst, optimize=True)


def convert_textures(meta):
    for name, t in meta["textures"].items():
        f = {k: ROOT / v for k, v in t["files"].items()}
        save_png(f["Diffuse"], OUT / "textures" / f"{name}_diff.png", DIFF_PX)
        save_png(f["nor_gl"], OUT / "textures" / f"{name}_nor.png", AUX_PX)
        save_png(f["Rough"], OUT / "textures" / f"{name}_rough.png", AUX_PX, mode="L")
    print("textures converted:", len(meta["textures"]))


def cube_faces(equirect, size):
    """Equirectangular image (H x W x 3, x = azimuth, top = up) -> dict of 6 square faces for MuJoCo's skybox.
    MuJoCo world is Z up; faces are named by the world direction they look at: +x (right), -x (left), +z (up),
    -z (down), +y (front), -y (back); see FACE_DIRS. Each face pixel's world direction is mapped back to longitude /
    latitude."""
    H, W, _ = equirect.shape
    u = (np.arange(size) + 0.5) / size * 2 - 1
    a, b = np.meshgrid(u, u)          # a: left->right, b: top->bottom
    out = {}
    for name, (fwd, right, down) in FACE_DIRS.items():
        d = np.array(fwd)[None, None] + a[..., None] * np.array(right)[None, None] + b[..., None] * np.array(down)[None, None]
        d /= np.linalg.norm(d, axis=-1, keepdims=True)
        lon = np.arctan2(d[..., 1], d[..., 0])                 # 0 along +x, counter-clockwise seen from above
        lat = np.arcsin(np.clip(d[..., 2], -1, 1))
        x = ((0.5 + lon / (2 * np.pi)) % 1.0) * W            # turning left (lon up) moves left in the panorama
        y = (0.5 - lat / np.pi) * H
        xi = np.clip(x.astype(int), 0, W - 1)
        yi = np.clip(y.astype(int), 0, H - 1)
        out[name] = equirect[yi, xi]
    return out


# MuJoCo skybox faces (fileright, fileleft, fileup, filedown, filefront, fileback). Each entry: (world direction the
# face shows, world direction of the image's right edge, world direction of the image's bottom). Checked by
# rendering views at azimuth 0, 90, 180, 270 deg and straight up: upright, seamless, not mirrored.
FACE_DIRS = {
    "right": ((1, 0, 0), (0, -1, 0), (0, 0, -1)),
    "left": ((-1, 0, 0), (0, 1, 0), (0, 0, -1)),
    "up": ((0, 0, 1), (0, -1, 0), (1, 0, 0)),
    "down": ((0, 0, -1), (0, -1, 0), (-1, 0, 0)),
    "front": ((0, 1, 0), (1, 0, 0), (0, 0, -1)),
    "back": ((0, -1, 0), (-1, 0, 0), (0, 0, -1)),
}


def convert_sky(meta):
    src = ROOT / meta["hdri"]["files"]["tonemapped"]
    eq = np.asarray(Image.open(src).convert("RGB"))
    faces = cube_faces(eq, SKY_PX)
    d = OUT / "sky"
    d.mkdir(parents=True, exist_ok=True)
    for name, img in faces.items():
        Image.fromarray(img).save(d / f"{meta['hdri']['id']}_{name}.png", optimize=True)
    print("sky converted:", meta["hdri"]["id"], eq.shape)


# ------------------------------------------------------------------ glTF -> OBJ
_COMP = {5120: np.int8, 5121: np.uint8, 5122: np.int16, 5123: np.uint16, 5125: np.uint32, 5126: np.float32}
_NCOMP = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4, "MAT4": 16}


def _accessor(g, bufs, i):
    a = g["accessors"][i]
    v = g["bufferViews"][a["bufferView"]]
    dt = np.dtype(_COMP[a["componentType"]])
    n = _NCOMP[a["type"]]
    start = v.get("byteOffset", 0) + a.get("byteOffset", 0)
    stride = v.get("byteStride", 0) or dt.itemsize * n
    raw = bufs[v["buffer"]]
    if stride == dt.itemsize * n:
        arr = np.frombuffer(raw, dt, a["count"] * n, start).reshape(a["count"], n)
    else:
        arr = np.stack([np.frombuffer(raw, dt, n, start + k * stride) for k in range(a["count"])])
    return arr.astype(np.float64) if dt != np.uint32 and dt != np.uint16 and dt != np.uint8 else arr.astype(np.int64)


def _node_matrix(nd):
    if "matrix" in nd:
        return np.array(nd["matrix"], float).reshape(4, 4).T
    m = np.eye(4)
    t, r, s = nd.get("translation", [0, 0, 0]), nd.get("rotation", [0, 0, 0, 1]), nd.get("scale", [1, 1, 1])
    x, y, z, w = r
    R = np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                  [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                  [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])
    m[:3, :3] = R * np.array(s)[None, :]
    m[:3, 3] = t
    return m


Y_UP_TO_Z_UP = np.array([[1, 0, 0, 0], [0, 0, -1, 0], [0, 1, 0, 0], [0, 0, 0, 1]], float)


def gltf_to_parts(path: Path):
    """Read a .gltf file. Returns a list of parts (one per primitive), each with world-space vertices (Z up),
    normals, uvs, triangle indices and the base colour texture path (or rgba)."""
    g = json.loads(path.read_text(encoding="utf-8"))
    bufs = [(path.parent / b["uri"]).read_bytes() for b in g["buffers"]]
    parts = []

    def visit(ni, parent):
        nd = g["nodes"][ni]
        m = parent @ _node_matrix(nd)
        if "mesh" in nd:
            for pr in g["meshes"][nd["mesh"]]["primitives"]:
                if pr.get("mode", 4) != 4:
                    continue
                at = pr["attributes"]
                pos = _accessor(g, bufs, at["POSITION"])
                nrm = _accessor(g, bufs, at["NORMAL"]) if "NORMAL" in at else None
                uv = _accessor(g, bufs, at["TEXCOORD_0"]) if "TEXCOORD_0" in at else None
                idx = _accessor(g, bufs, pr["indices"]).reshape(-1, 3) if "indices" in pr else \
                    np.arange(len(pos)).reshape(-1, 3)
                M = Y_UP_TO_Z_UP @ m
                p = (M[:3, :3] @ pos.T).T + M[:3, 3]
                if nrm is not None:
                    nrm = (np.linalg.inv(M[:3, :3]).T @ nrm.T).T
                    nrm /= np.maximum(np.linalg.norm(nrm, axis=1, keepdims=True), 1e-9)
                tex, rgba = None, [0.8, 0.8, 0.8, 1.0]
                if "material" in pr:
                    pbr = g["materials"][pr["material"]].get("pbrMetallicRoughness", {})
                    rgba = pbr.get("baseColorFactor", rgba)
                    if "baseColorTexture" in pbr:
                        img = g["images"][g["textures"][pbr["baseColorTexture"]["index"]]["source"]]
                        tex = path.parent / img["uri"]
                parts.append(dict(v=p, n=nrm, uv=uv, f=idx, tex=tex, rgba=rgba))
        for c in nd.get("children", []):
            visit(c, m)

    scene = g["scenes"][g.get("scene", 0)]
    for ni in scene["nodes"]:
        visit(ni, np.eye(4))
    return parts


def write_obj(part, dst: Path):
    lines = []
    for v in part["v"]:
        lines.append(f"v {v[0]:.5f} {v[1]:.5f} {v[2]:.5f}")
    if part["uv"] is not None:
        for t in part["uv"]:
            lines.append(f"vt {t[0]:.5f} {1.0 - t[1]:.5f}")       # glTF UV origin is top-left, OBJ bottom-left
    if part["n"] is not None:
        for n in part["n"]:
            lines.append(f"vn {n[0]:.4f} {n[1]:.4f} {n[2]:.4f}")
    has_t, has_n = part["uv"] is not None, part["n"] is not None
    for a, b, c in part["f"] + 1:
        if has_t and has_n:
            lines.append(f"f {a}/{a}/{a} {b}/{b}/{b} {c}/{c}/{c}")
        elif has_t:
            lines.append(f"f {a}/{a} {b}/{b} {c}/{c}")
        elif has_n:
            lines.append(f"f {a}//{a} {b}//{b} {c}//{c}")
        else:
            lines.append(f"f {a} {b} {c}")
    dst.write_text("\n".join(lines) + "\n", encoding="ascii")


def convert_models(meta):
    for name, m in meta["models"].items():
        parts = gltf_to_parts(ROOT / m["gltf"])
        d = OUT / "models" / name
        d.mkdir(parents=True, exist_ok=True)
        allv = np.concatenate([p["v"] for p in parts])
        man = dict(source=m["url"], authors=m["authors"], parts=[],
                   bbox_min=allv.min(0).round(4).tolist(), bbox_max=allv.max(0).round(4).tolist(),
                   triangles=int(sum(len(p["f"]) for p in parts)))
        for k, p in enumerate(parts):
            obj = d / f"{name}_{k}.obj"
            write_obj(p, obj)
            entry = dict(obj=obj.name, rgba=[round(float(c), 4) for c in p["rgba"]], triangles=int(len(p["f"])))
            if p["tex"] is not None:
                png = d / (Path(p["tex"]).stem + ".png")
                save_png(p["tex"], png, DIFF_PX)
                entry["texture"] = png.name
            man["parts"].append(entry)
        (d / "manifest.json").write_text(json.dumps(man, indent=1), encoding="utf-8")
        size = man["bbox_max"][0] - man["bbox_min"][0], man["bbox_max"][1] - man["bbox_min"][1], man["bbox_max"][2] - man["bbox_min"][2]
        print(f"model {name:16s} parts {len(parts)} triangles {man['triangles']:6d} size {size[0]:.2f} x {size[1]:.2f} x {size[2]:.2f} m")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--convert", action="store_true", help="convert only, from files already in assets/raw/")
    a = ap.parse_args()
    if a.convert:
        meta = json.loads((RAW / "polyhaven" / "meta.json").read_text(encoding="utf-8"))
    else:
        meta = fetch_all()
    convert_textures(meta)
    convert_sky(meta)
    convert_models(meta)
    (OUT / "sources.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")


if __name__ == "__main__":
    sys.exit(main())
