"""Draws model_diagram.png: the combined model (WavLM-large + Whisper large-v3)."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

FROZEN, TUNED, NEW = "#dfe3e8", "#bcd4ee", "#f6d39a"


def box(ax, x, y, w, h, text, color, hatch=None):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02", fc=color, ec="#333",
                                lw=1, hatch=hatch))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=8.5)


def arrow(ax, x1, y1, x2, y2):
    ax.annotate("", (x2, y2), (x1, y1), arrowprops=dict(arrowstyle="->", lw=1.1, color="#333"))


fig, ax = plt.subplots(figsize=(10, 3.6))
ax.set_xlim(-0.1, 10.35)
ax.set_ylim(-0.2, 3.6)
ax.axis("off")

box(ax, 0.0, 1.45, 1.15, 0.7, "Audio clip\n16 kHz, first 8 s", "white")
rows = [  # y, model, input, pretrained part, mean, weight
    (2.55, "WavLM-large (317M)", "waveform", "CNN feature encoder\n(frozen)",
     "24 transformer layers\n(fine-tuned)", "mean over\nreal frames", "× 0.6\n(2 seeds)"),
    (0.35, "Whisper large-v3 encoder (635M)", "log-mel, 10 s", "2 conv + lower 24 layers\n(frozen)",
     "top 8 of 32 layers\n(fine-tuned)", "mean over\nreal frames", "× 0.4\n(3 seeds)"),
]
for y, name, inp, frozen, tuned, mean, weight in rows:
    ax.text(1.45, y + 0.88, name, fontsize=9, fontweight="bold")
    box(ax, 1.45, y, 1.0, 0.7, inp, "white")
    box(ax, 2.65, y, 1.6, 0.7, frozen, FROZEN)
    box(ax, 4.45, y, 1.6, 0.7, tuned, TUNED)
    box(ax, 6.25, y, 1.15, 0.7, "linear 256\n+ " + mean, NEW)
    box(ax, 7.6, y, 0.9, 0.7, "linear 4\nsoftmax", NEW)
    arrow(ax, 1.15, 1.8, 1.45, y + 0.35)
    for x1, x2 in [(2.45, 2.65), (4.25, 4.45), (6.05, 6.25), (7.4, 7.6)]:
        arrow(ax, x1, y + 0.35, x2, y + 0.35)
    ax.text(8.62, y + 0.35, weight, fontsize=8, va="center")
    arrow(ax, 8.5, y + 0.35, 9.25, 1.8)
box(ax, 9.25, 1.45, 0.95, 0.7, "average,\nargmax", "white")
ax.text(9.72, 1.2, "anger / joy /\nneutral / sadness", ha="center", va="top", fontsize=8)

for i, (color, label) in enumerate([(FROZEN, "pretrained, frozen"),
                                    (TUNED, "pretrained, fine-tuned from epoch 2"),
                                    (NEW, "new layers, trained from scratch")]):
    ax.add_patch(FancyBboxPatch((0.0 + 3.2 * i, -0.05), 0.25, 0.18, boxstyle="square,pad=0",
                                fc=color, ec="#333", lw=0.8))
    ax.text(0.33 + 3.2 * i, 0.04, label, fontsize=8.5, va="center")
fig.tight_layout()
fig.savefig("model_diagram.png", dpi=220, bbox_inches="tight")
