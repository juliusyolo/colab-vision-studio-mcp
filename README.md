# Colab Vision & Enhance Studio MCP

Universal one-click MCP service to run mainstream open-source **Cutout / Segmentation / Depth**, **Super-Resolution / AI Video Frame Interpolation**, and **Talking-Head Lip-Sync** models on Google Colab GPUs from macOS, Linux, or Windows — zero local repo cloning required.

## Built-in Open-Source Models (All Ungated!)

### 1. Cutout, Segmentation & Depth (`vision_segment`)
| Preset | Upstream Repo | Highlights |
|---|---|---|
| `birefnet` | `ZhengPeng7/BiRefNet` | Default MIT SOTA hair-level transparent RGBA PNG cutout (images & video) |
| `birefnet-portrait` | `ZhengPeng7/BiRefNet-portrait` | Portrait-tuned hair & human subject cutout |
| `rmbg-1.4` | `briaai/RMBG-1.4` | Fast background removal (images & video) |
| `sam2-hiera-large` | `facebook/sam2.1-hiera-large` | Meta SAM 2.1 Large promptable (`points`, `point_labels`, `box`, or auto foreground) on images & MP4 video via native Transformers |
| `sam2-hiera-base-plus` | `facebook/sam2.1-hiera-base-plus` | Faster Meta SAM 2.1 Base+ for images & video object tracking |
| `depth-anything-v2-large` | `depth-anything/Depth-Anything-V2-Large-hf` | SOTA monocular depth maps (`gray`, `inferno`, `turbo`) for images & video |
| `depth-anything-v2-small` | `depth-anything/Depth-Anything-V2-Small-hf` | Ultra-fast monocular depth estimation |

### 2. Image & Video Enhancement — SR & Frame Interpolation (`vision_enhance`)
| Preset | Upstream Source | Highlights |
|---|---|---|
| `realesrgan-x4` | `xinntao/Real-ESRGAN` (`RealESRGAN_x4plus.pth`) | Default 4x SR via modern `spandrel` tiled GPU inference (no broken `basicsr`, preserves alpha & video audio) |
| `realesrgan-x2` | `xinntao/Real-ESRGAN` (`RealESRGAN_x2plus.pth`) | Clean 2x photo & video super-resolution |
| `realesrgan-anime` | `xinntao/Real-ESRGAN` (`RealESRGAN_x4plus_anime_6B.pth`) | 4x anime, line-art, and illustration restoration |
| `swin2sr-x4` | `caidas/swin2SR-realworld-sr-x4-64-bsrgan-psnr` | Native Transformers tiled 4x real-world super-resolution |
| `rife-v4.25` | `hzwer/Practical-RIFE` (`flownet_v4.25.pkl`) | Pure PyTorch IFNet optical-flow 2x/4x/60fps video frame interpolation preserving audio |

### 3. Talking-Head Lip-Sync (`vision_lipsync`)
| Preset | Upstream Repo | Highlights |
|---|---|---|
| `latentsync-1.5` | `ByteDance/LatentSync-1.5` | Diffusion audio-driven lip-sync with temporal consistency & DeepCache; auto-converts still portrait images to 25fps MP4 |
| `musetalk-1.5` | `TMElyralab/MuseTalk` | Real-time latent talking-head dubbing with configurable `bbox_shift`; supports portrait videos or still images |

## Quick Start
```bash
# 1. Authenticate Google Colab once
uvx --from google-colab-cli colab --auth oauth2 sessions

# 2. Launch MCP server directly via uvx
uvx --from git+https://github.com/juliusyolo/colab-vision-studio-mcp@v1.0.0 colab-vision-studio-mcp
```
