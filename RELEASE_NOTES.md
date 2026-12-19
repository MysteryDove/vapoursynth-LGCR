**`core.lgcr.Recon(src)` now uses Algo 7, Spline36 and adaptive back-projection on the CPU.** For the v2.1.0 guided Lanczos3 preset, set `algo=2`. Algorithm numbers are unchanged. Algo 4 is deprecated.

## Which algorithm should I use?

- **Algo 6** transfers luma detail where brightness and color edges agree. Choose it for speed on CPU.
- **Algo 7 (default)** compares sharp and blurred edges, then corrects colors that fail to reproduce the original 4:2:0 samples when downsampled. It blends toward Algo 6 on uncertain edges and reduces correction on heavily compressed frames to limit bleeding and ringing.
- **Algo 8** suppresses purple and green fringes and limits their return during back-projection. Try it on short, bright edges like the [fingertips in this 6× comparison](https://github.com/MysteryDove/vapoursynth-LGCR/blob/fc2622ae9324adf4a82617806135514100427875/README.md#visual-example). Stick with Algo 7 if painted two-tone lines fade or flicker.

In clean synthetic tests with Spline36, both 7 and 8 reduced mean absolute chroma error near edges versus Algo 6 by **31% on single edges** and **17% on mixed scenes**. On 144 synthetic short highlights with displaced color, Algo 8 reduced error by **36%** versus Algo 6. It also increased error on 10 of 144 painted controls versus Algo 7.

## Recon speed

Median FPS for `YUV420P16` → `YUV444P16` at the original resolution.

| Input | Algorithm | CPU | CUDA host | Vulkan host | CUDA GPU Node | Vulkan GPU Node |
|---|---|---:|---:|---:|---:|---:|
| 1080p | Algo 7 | 164.7 | 1,131.3 | 1,470.9 | 2,101.1 | 2,052.9 |
| 1080p | Algo 8 | 157.2 | 1,120.3 | 1,460.6 | 2,096.9 | 1,992.2 |
| 4K UHD | Algo 7 | 42.0 | 282.7 | 360.9 | 681.0 | 676.0 |
| 4K UHD | Algo 8 | 41.0 | 277.1 | 347.9 | 634.2 | 663.2 |

**Host** includes per-frame GPU transfers. **GPU Node** keeps frames in VRAM and includes a final download to finish queued work. Decoding is excluded.

Local Linux x64 release build, GCC 15.2, VapourSynth R81, Ryzen 9 5950X and GeForce RTX 5080. Eight runs per setting, eight workers, eight requests in flight, one cached six-frame pan. Performance varies with content and hardware.

## GPU Node support

On VapourSynth R81, `Recon` and `TRecon` accept and return GPU nodes. Upload once and download when the next filter needs CPU frames. Both backends detect VapourSynth Classic frame memory automatically.

CUDA `Recon` can submit the next frame while reading back the current frame’s adaptive BP settings. With concurrent GPU requests and enough free VRAM, it automatically adds a second workspace (about 100 MiB at 1080p or 386 MiB at 4K). It keeps one workspace on a tight budget. For host frames, CUDA reuses pinned memory for chroma downloads when available.

```python
from vapoursynth import core

gpu = src.std.GPUUpload()
out_gpu = core.lgcr.Recon(gpu, backend="vulkan")  # Or backend="cuda"
out = out_gpu.std.GPUDownload()
```

GPU processing needs same-size 4:2:0, Algo 7 or 8, Spline36 and positive strength. Keep `area`, `soft`, `fallback` and `texture` enabled. For `TRecon`, set `algo=7` or `algo=8` explicitly to run reconstruction, motion search and blending on the GPU. Its default is still Algo 2.

## Downsample

Use `core.lgcr.Downsample(src444, quality=3)` to reduce halos and aliasing in fine patterns. Try `strength=0.5` if thin lines flicker during pans. The default remains `quality=0`.

## Downloads

Each archive contains one plugin. CPU processing needs no GPU driver. With host frames, a bundled GPU backend can fall back to CPU if no compatible device is available. GPU nodes require a working GPU backend.

| Platform | Backends |
|---|---|
| Windows x64 / Linux x64 | CPU (AVX2), CUDA, Vulkan |
| Linux ARM64 | CPU (NEON), Vulkan |
| macOS Apple Silicon | CPU (NEON) |

[Installation and parameters](https://github.com/MysteryDove/vapoursynth-LGCR/blob/fc2622ae9324adf4a82617806135514100427875/README.md#quick-start) · [Algorithm details and ablations](https://github.com/MysteryDove/vapoursynth-LGCR/blob/fc2622ae9324adf4a82617806135514100427875/paper/paper.md#39-algo-7-and-the-current-default)
