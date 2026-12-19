# LGCR

LGCR uses luma edges to reduce color bleed and jagged edges when converting
subsampled video to **YUV 4:4:4** in VapourSynth 4.

## Visual Example

The comparison below shows the same crop from left to right: **Original**,
**Plain** reconstruction (`strength=0`), and **LGCR** reconstruction.

![LGCR comparison: Original | Plain | LGCR](compare_coat.png)

**Hand detail (6×)**

![Hand at 6× magnification with original RGB, default Algo 7, Algo 8 and the amplified difference between the original and Algo 8](compare_default.png)

**The second panel uses the defaults.** For the purple and green fringes on the lowest finger,
try `core.lgcr.Recon(src, algo=8)` on same-size 4:2:0. Check painted lines for fading or flicker.

Both calls use the same bilinearly downsampled BT.709 4:2:0 P16 input.
Diff shows `16 × |original RGB − Algo 8|` per channel.

## Quick start

[Download a build](https://github.com/MysteryDove/vapoursynth-LGCR/releases)
or [build from source](#build). Put the plugin in your VapourSynth autoload
directory or load it with `core.std.LoadPlugin`.

| Platform | Plugin | Backends |
|---|---|---|
| Linux x64 / Windows x64 | `liblgcr.so` / `lgcr.dll` | CPU (AVX2), CUDA, Vulkan |
| Linux ARM64 | `liblgcr.so` | CPU (NEON), Vulkan |
| macOS Apple Silicon | `liblgcr.dylib` | CPU (NEON) |

Each archive contains one plugin. The default CPU path works without GPU drivers or SDKs.
For host frames, a bundled GPU backend falls back to CPU if no compatible device is available.
GPU-resident frames require a working GPU backend.

```python
from vapoursynth import core

src = core.ffms2.Source("input.mkv")  # Replace with your source filter
out = core.lgcr.Recon(src)            # Algo 7 + Spline36
out.set_output()
```

`Recon` accepts fixed-size planar YUV 4:2:0, 4:2:2 or 4:4:4 (8–16 bit integer or 32-bit float).
It preserves bit depth, e.g. `YUV420P16` → `YUV444P16`. Luma stays unchanged unless you resize.
To keep the previous guided Lanczos3 default, use `core.lgcr.Recon(src, algo=2)`.

## Recon parameters

| Parameter | Default | What it does |
|---|---|---|
| `algo` | `7` | `7` refines aligned edges. `8` adds fringe suppression. `6` transfers detail faster on CPU. `2` uses guided interpolation. `4` is deprecated. |
| `strength` | `0.8` | Luma guidance (0–1). Lower it if texture leaks into color. Zero disables guidance. |
| `bp` | `1` with defaults | Back-projection strength (0–1) for same-size 4:2:0. Lower it if soft edges flatten or artifacts stand out. |
| `kernel` | `"spline36"` on 7/8 | Base resize filter. Try `"spline16"` on compressed video. |
| `width`, `height` | Input size | Resize luma and chroma together, e.g. `width=3840, height=2160`. |
| `loc` | Frame metadata | Fix shifted color with `"left"` or `"center"`. Keep `_ChromaLocation` for top or bottom siting. |
| `bm` | `False` | Denoise chroma using similar patches. See the edge mask below to protect detail. |
| `backend` | `"cpu"` | `"cuda"` and `"vulkan"` require same-size 4:2:0, Algo 7/8, Spline36 and `strength > 0`. Keep `area`, `soft`, `fallback` and `texture` enabled. |

<details>
<summary>Protect edges when using BM</summary>

Leave BM off for clean sources. On noisy clips, denoise flat areas and restore
edges from the result without BM. This runs Recon twice at the source size.

```python
import vapoursynth as vs

plain = core.lgcr.Recon(src)
denoised = core.lgcr.Recon(src, bm=True)
y = core.std.ShufflePlanes(src, 0, vs.GRAY)
edges = y.std.Sobel(scale=2).std.Maximum()
out = core.std.MaskedMerge(denoised, plain, edges, planes=[1, 2], first_plane=True)
```

Raise `scale` to protect fainter edges or remove `Maximum()` for a narrower mask.
This luma mask can miss lines that change only in color. Swap `denoised` and
`plain` to apply BM only at edges.

</details>

<details>
<summary>Resizing and edge protection</summary>

Other kernels are `"bilinear"`, `"bicubic"`, `"jinc"` and `"lanczos"` (default
for Algo 2/4/6). Both `loc` overrides center chroma vertically. Missing metadata defaults to `"left"`.

| Parameter | Default | What it does |
|---|---|---|
| `taps` | `3` | Lanczos or Jinc radius (1–64). Setting only `taps` selects Lanczos. |
| `b`, `c` | `0`, `0.6` | Bicubic shape. Raise `b` for smoother edges or `c` for sharper edges. |
| `ar` | `0` | Allowed overshoot beyond the local color range. Negative disables clamping. |
| `sparse` | `True` | Skip guidance in flat areas to save work. |
| `sigma` | `0.01` | Raise to ignore small brightness variations and increase BM denoising. |
| `stretch` | `1` | Extend sampling along edges. Zero removes the directional stretch. |
| `ms` | `1` | Reduce guidance where brightness and color edges disagree (0–1). |
| `reg` | `0.005` | Stabilize local color predictions on Algo 4/6/7/8. Higher values transfer less detail. |
| `qgate` | `1` | Reject unreliable detail transfer on Algo 6/7/8. Lower values admit weaker matches (0–1). |
| `area` | On for 7/8 | Account for how much each luma pixel overlaps a chroma sample. Off uses the legacy box filter. |
| `soft` | `True` | On 7/8, test whether blurred luma better explains the color edge. |
| `fallback` | `True` | With `soft` on, blend toward Algo 6 when the edge is partly blurred. |
| `texture` | `True` | On 7/8, reduce extra detail where edges point in conflicting directions. |

</details>

<details>
<summary>Back-projection (BP) and fringe suppression</summary>

BP corrects the output so downsampling it reproduces the input more closely.
The `bp` limit defaults to `min(strength / 0.8, 1)` on Algo 7/8 and `0` otherwise.
An explicit value overrides that limit. Adaptive BP can skip unreliable corrections.

| Parameter | Default | What it does |
|---|---|---|
| `bpkernel` | `"adaptive"` on 7/8, otherwise `"area"` | Source downsampling filter. Adaptive estimates a filter mix and strength per frame. |
| `abp` | On for 7/8 | Reduce BP locally where the correction is unreliable. |
| `bpframe` | `True` | Reduce adaptive BP on heavily compressed frames. |
| `bpsoft` | `True` | Adjust the adaptive filter mix to protect soft edges. |
| `bplocal` | `True` | With adaptive BP and `abp`, use local confidence to scale each correction. |
| `bpbleed` | `True` | With adaptive BP and `abp`, limit color spread across boundaries. |
| `fringe` | On for 8 only | Reduce purple and green fringes on short highlights where the background colors differ. Long fringes may remain. Painted two-tone details can fade. |
| `fringebp` | Follows `fringe` | Limit how much BP strengthens detected fringes. Use `fringe=False, fringebp=True` for this protection alone. |

Fringe controls require Algo 7/8, same-size 4:2:0 and positive `strength`.
On 7/8, `bpkernel` also accepts `"lanczos"` (3 lobes), `"triangle"` or `"mix"` (equal Area and Lanczos).
For experiments, `"auto"` estimates a mix, `"fit"` uses patch fitting alone and `"hard"` picks one filter.

</details>

<details>
<summary>Guided interpolation (Algo 2 and deprecated Algo 4)</summary>

These settings have no effect on Algo 7 or 8. Try one change at a time,
e.g. `core.lgcr.Recon(src, algo=2, sratio=0.10)` if color crosses a sharp edge.

| Parameter | Default | Lower | Higher |
|---|---|---|---|
| `sratio` | `0.15` | `0.10` reduces bleed at sharp edges but can accentuate noise. | `0.25` tolerates more brightness variation but can blur edges. |
| `sdb` | `3` | `1.5` follows subtle brightness changes but can make gradients look stepped. | `5` smooths gradients but can soften faint color boundaries. |
| `gsigma` | `2.5` | `1.5` keeps edge repairs local to preserve fine detail. | `4` draws from farther away and can soften fine lines. |
| `rescue` | `1` | `0.5` keeps more of the original color. `0` disables repair and `gsigma`. | `1` (maximum) draws more color from the same side of the edge to correct bleed. |

| Switch | Default | Off | On |
|---|---|---|---|
| `ridge` | `True` | Follow brightness edges more closely, even on thin lines. | Reduce guidance on thin lines to keep their color from breaking up. |
| `cedge` | `False` | Let sharp brightness edges sharpen broad color transitions. | Preserve soft color transitions, even where brightness changes abruptly. |

</details>

## Other filters

| Call | Use |
|---|---|
| `core.lgcr.Downsample(out, quality=3)` | Convert even-sized 4:4:4 to 4:2:0. Reduce color halos and aliasing in fine patterns. Y stays unchanged. |
| `core.lgcr.Sharpen(out, alpha=0.3)` | Sharpen luma and chroma at the original size and format. |
| `core.lgcr.TRecon(src, algo=7)` | Reconstruct 4:4:4 with neighboring frames to reduce chroma noise and flicker. Try `algo=8` for purple/green fringes. |

<details>
<summary>Downsample, Sharpen and TRecon parameters</summary>

| Filter | Parameter | How to tune it |
|---|---|---|
| Downsample | `quality=0` | `3` filters repeating color patterns even at constant brightness. Modes `0`–`2` use luma edges and check more directions at higher settings. |
| | `kernel="spline36"` | Base filter. Also accepts `"lanczos3"` or `"binomial"`. |
| | `strength=1` | In mode `3`, keep `1` to suppress repeating patterns. Try `0.5` if thin lines flicker during pans. Zero uses only the base filter. |
| | `loc="left"` | Match the decoder. Also accepts `"center"`, `"topleft"`, `"top"`, `"bottomleft"` or `"bottom"`. |
| Sharpen | `alpha=0.3` | Raise for stronger sharpening. Lower if noise stands out. Zero bypasses the filter. |
| | `gspatial=1.2` | Raise for wider details or lower for finer ones. |
| TRecon | `algo=2` | Legacy guided Lanczos3. `6`, `7` and `8` reuse Recon results and blend motion-matched colors. |
| | `trad=1` | Frames on each side (0–8). Try `2` for noise or slow pans. Lower to limit trails and cost. Zero disables temporal processing. |
| | `tsearch=6` | Search radius in luma pixels (0–64). Raise for faster motion. Zero compares only the same position. |
| | `tsad=0.02` | Lower to reject uncertain matches and reduce ghosting. Raise for noisy clips. |
| | `sparse` | Off for Algo 2, on for 6–8. Enable to skip spatial guidance in flat areas. |

Sharpen also accepts `sigma`, `sratio` and `ar`. TRecon requires a known frame
count and respects `_SceneChangePrev` and `_SceneChangeNext`. It accepts Recon's
`strength`, `kernel`, `loc`, `sigma`, `stretch`, `ms`, `ar`, `bm`, `bp` and `bpkernel`.
Algo 2 also accepts `sratio`, `sdb`, `gsigma` and `ridge`. It skips neighbors
with different chroma siting unless you set `loc`. On 7/8, `fringe` and
`fringebp` work as above.

`core.lgcr.TRecon(src, algo=7, backend="vulkan")` runs reconstruction, motion search
and blending on the GPU. Algo 8 and `backend="cuda"` work under the same conditions as Recon.

</details>

## Build

Activate your VapourSynth environment and run these commands from the project root.

```sh
meson setup build -Dtests=false
meson compile -C build
```

Add `-Dvulkan=true` (Vulkan headers and glslang) or `-Dcuda=true` (CUDA Toolkit on
Linux or Windows x64 with MSVC) to `meson setup`. You can enable both.
Host-frame Vulkan needs a 1.2 compute device
with FP64, buffer device addresses, subgroup operations and 8/16-bit storage.
Use `-Dsimd=scalar` on x86 CPUs without AVX2.

Both backends detect Classic frame memory automatically. For R81 GPU clips,
build with `-Dgpu_io=true`, R81 and Vulkan 1.4 headers. The GPU release builds
include this support. Upload once with `src.std.GPUUpload()`.
Recon and TRecon stay resident with adaptive or fixed BP, or `bp=0`.
Call `.std.GPUDownload()` when a CPU filter needs the output.

## Paper and evaluation

[Paper](paper/paper.md) · [Protocol](evaluation/protocol.md) · [Results](evaluation/results/test.md) · [MIT license](LICENSE)

<details>
<summary>Reproduce the Algo 7 study (requires FFmpeg with libx264)</summary>

```sh
LGCR_PLUGIN="$PWD/build/liblgcr.so" OPENBLAS_NUM_THREADS=1 python3 -m evaluation.v4_defaults --out build/p16
```

</details>
