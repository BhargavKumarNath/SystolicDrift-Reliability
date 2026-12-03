"""Compose the GitHub social preview (1280x640) from committed figures.

    uv run python scripts/make_social_preview.py   # writes docs/social-preview.png

GitHub has no API for this image: upload it under Settings, General, Social preview.
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

REPO = Path(__file__).resolve().parents[1]
FIGURES = ("v04_format_error_ladder.png", "v05_pareto_bf16_accumulation.png")
OUTPUT = REPO / "docs" / "social-preview.png"
WIDTH, HEIGHT, DPI = 1280, 640, 100


def main() -> None:
    fig = plt.figure(figsize=(WIDTH / DPI, HEIGHT / DPI), dpi=DPI, facecolor="#fcfcfb")
    fig.text(
        0.5, 0.91, "SystolicDrift Reliability", ha="center", fontsize=34, weight="bold"
    )
    fig.text(
        0.5,
        0.83,
        "How arithmetic choices change the numerics of LLM inference",
        ha="center",
        fontsize=18,
    )
    for i, name in enumerate(FIGURES):
        ax = fig.add_axes((0.02 + 0.49 * i, 0.09, 0.47, 0.68))
        ax.imshow(plt.imread(REPO / "figures" / name), interpolation="antialiased")
        ax.axis("off")
    fig.text(
        0.5,
        0.03,
        "Software emulation on CPU and MPS. No result is a hardware measurement.",
        ha="center",
        fontsize=13,
        color="#52514e",
    )
    fig.savefig(OUTPUT, dpi=DPI)
    plt.close(fig)
    print(f"wrote {OUTPUT.relative_to(REPO)}")


if __name__ == "__main__":
    main()
