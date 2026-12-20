"""Sample high-resolution image dataset generator for ZeroCopy_RAM_Processor.

Generates real PNG test images on disk (using NumPy + Pillow) so students can
either load the committed starter images in ``sample_data/images/`` or generate
a 500+ image high-resolution batch on demand without bloating the Git repository.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw


def generate_sample_images(
    output_dir: str | Path,
    count: int = 24,
    resolution: int = 512,
) -> list[Path]:
    """Create ``count`` high-contrast synthetic RGB test images with rich edges."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    yy, xx = np.mgrid[0:resolution, 0:resolution].astype(np.float32)
    xn = xx / max(1, resolution - 1)
    yn = yy / max(1, resolution - 1)

    created: list[Path] = []
    for i in range(count):
        fx = 2.0 + (i % 6) * 1.1
        fy = 2.5 + ((i // 2) % 5) * 1.2
        r = (0.5 + 0.5 * np.sin(2 * np.pi * (fx * xn + 0.15 * i))) * 210 + 25
        g = (0.5 + 0.5 * np.cos(2 * np.pi * (fy * yn - 0.11 * i))) * 200 + 30
        b = (0.5 + 0.5 * np.sin(2 * np.pi * ((xn - yn) * (2.0 + 0.25 * (i % 7))))) * 220 + 20

        arr = np.stack([r, g, b], axis=-1).clip(0, 255).astype(np.uint8)
        img = Image.fromarray(arr, mode="RGB")
        draw = ImageDraw.Draw(img)

        # Draw crisp geometric shapes & grid lines so edge/unsharp filters are clearly visible
        step = max(32, resolution // 8)
        for pos in range(step, resolution, step):
            draw.line([(pos, 0), (pos, resolution)], fill=(235, 240, 255), width=1)
            draw.line([(0, pos), (resolution, pos)], fill=(235, 240, 255), width=1)

        cx = int(resolution * (0.25 + 0.5 * ((i * 29) % 100) / 100.0))
        cy = int(resolution * (0.25 + 0.5 * ((i * 47) % 100) / 100.0))
        rad = max(24, resolution // 6)
        draw.ellipse(
            [(cx - rad, cy - rad), (cx + rad, cy + rad)],
            outline=(255, 230, 80),
            width=max(3, resolution // 96),
        )
        draw.rectangle(
            [(resolution // 10, resolution // 10), (resolution // 3, resolution // 3)],
            outline=(80, 255, 210),
            width=max(2, resolution // 128),
        )

        path = out / f"sample_{i:04d}.png"
        img.save(path, format="PNG", compress_level=6)
        created.append(path)

    return created


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate sample high-resolution PNG images.")
    parser.add_argument(
        "--out",
        default=str(Path(__file__).resolve().parent / "images"),
        help="Destination folder for generated PNGs",
    )
    parser.add_argument("--count", type=int, default=24, help="Number of images to create")
    parser.add_argument("--resolution", type=int, default=512, help="Width & height in pixels")
    args = parser.parse_args()
    paths = generate_sample_images(args.out, count=args.count, resolution=args.resolution)
    print(f"Generated {len(paths)} images ({args.resolution}x{args.resolution}) in {args.out}")


if __name__ == "__main__":
    main()
