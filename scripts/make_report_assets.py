"""Build every table and figure used by report/report.tex from the saved benchmark results.

Nothing in the report's tables is typed by hand: re-running the benchmark and then this
script regenerates them.

    python scripts/run_benchmark.py --config configs/default.yaml
    python scripts/run_benchmark.py --config configs/jpeg_sweep.yaml
    python scripts/make_report_assets.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from imgcompress import metrics  # noqa: E402

RES = ROOT / "results" / "default"
JPEG = ROOT / "results" / "jpeg_sweep"
OUT_TAB = ROOT / "report" / "generated"
OUT_FIG = ROOT / "report" / "figures"

# settings used in the midterm report, and the numbers that report published (Tables 1-3)
MIDTERM = [
    ("dct(threshold=50)", "DCT ($T{=}50$)", 30.434, 0.721, 18.27),
    ("wavelet(wavelet=haar, level=1, threshold=50)", "Wavelet (Haar, 1 level, $T{=}50$)", 32.682, 0.882, 10.61),
    ("svd(k=40)", "SVD ($k{=}40$)", 32.918, 0.881, 7.41),
    ("pca(n_components=30)", "PCA ($k{=}30$)", 28.495, 0.306, 59.44),
    ("kmeans(n_clusters=4)", "K-Means ($K{=}4$)", 28.510, 0.712, -17.92),
    ("cnn(latent_dim=512)", "CNN autoencoder ($d{=}512$)$^\\dagger$", 28.463, 0.421, 57.56),
]
MAIN_ROWS = [("jpeg(quality=50)", "JPEG ($Q{=}50$)", "Reference")] + \
            [(k, n, f) for (k, n, *_), f in zip(MIDTERM, ["Classical"] * 3 + ["ML"] * 2 + ["DL"])]
CNN_ROWS = [
    ("cnn(latent_dim=512)", "512", "MSE + 0.5(1$-$SSIM)", "main model"),
    ("cnn(latent_dim=512, ssim_weight=0.0)", "512", "MSE only", "loss ablation"),
    ("cnn(latent_dim=128)", "128", "MSE + 0.5(1$-$SSIM)", "latent ablation"),
    ("cnn(latent_dim=2048)", "2048", "MSE + 0.5(1$-$SSIM)", "latent ablation"),
]
CNN_PARAMS = {"128": 2_777_761, "512": 10_458_145, "2048": 41_179_681}
METHOD_NAMES = {"jpeg": "JPEG", "dct": "DCT", "wavelet": "Wavelet", "svd": "SVD", "pca": "PCA",
                "kmeans": "K-Means", "cnn": "CNN AE"}


def safe(label: str) -> str:
    return label.replace(" ", "").replace("(", "_").replace(")", "").replace(",", "_").replace("=", "")


def fmt(x, nd=2):
    return "--" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x:.{nd}f}"


def jpeg_psnr_at(bpp: float, jpeg: pd.DataFrame) -> float:
    """JPEG PSNR at a given bpp, interpolated linearly in log(bpp); NaN outside the measured range."""
    j = jpeg.sort_values("bpp")
    if bpp < j["bpp"].min() or bpp > j["bpp"].max():
        return float("nan")
    return float(np.interp(np.log(bpp), np.log(j["bpp"]), j["psnr_mean"]))


def write(name: str, text: str) -> None:
    OUT_TAB.mkdir(parents=True, exist_ok=True)
    (OUT_TAB / name).write_text(text, encoding="utf-8")
    print("wrote", OUT_TAB / name)


def main() -> None:
    df = pd.read_csv(RES / "results.csv")
    jpeg = pd.read_csv(JPEG / "results.csv")
    allres = pd.concat([df[df.method != "jpeg"], jpeg], ignore_index=True)
    row = {r.label: r for r in df.itertuples()}

    # ---------------- Table: midterm numbers vs corrected re-evaluation ----------------
    lines = []
    for key, name, p_old, s_old, save_old in MIDTERM:
        r = row[key]
        lines.append(f"{name} & {p_old:.2f} & {s_old:.3f} & {save_old:.1f} & "
                     f"\\textbf{{{r.psnr_mean:.2f}}} & {r.ssim_mean:.3f} & {r.space_saving_pct:.1f} \\\\")
    write("table_midterm.tex", "\n".join(lines) + "\n")

    # ---------------- Table: main comparison ----------------
    lines = []
    prev = None
    for key, name, fam in MAIN_ROWS:
        r = row[key]
        if prev is not None and fam != prev:
            lines.append("\\midrule")
        prev = fam
        ref = jpeg_psnr_at(r.bpp, jpeg)
        delta = "below JPEG range" if np.isnan(ref) and r.bpp < jpeg.bpp.min() else \
            ("above JPEG range" if np.isnan(ref) else f"{r.psnr_mean - ref:+.2f}")
        fit = "--" if r.fit_seconds < 0.5 else f"{r.fit_seconds:.0f}"
        lines.append(f"{name} & {r.psnr_mean:.2f} $\\pm$ {r.psnr_std:.2f} & {r.ssim_mean:.3f} & "
                     f"{r.bpp:.3f} & {r.compression_ratio:.1f}$\\times$ & {delta} & {r.ms_per_image:.1f} & {fit} \\\\")
    write("table_main.tex", "\n".join(lines) + "\n")

    # ---------------- Table: CNN ablation ----------------
    hist = json.loads((RES / "training_history.json").read_text()) if (RES / "training_history.json").exists() else {}
    lines = []
    for key, d, loss, note in CNN_ROWS:
        if key not in row:
            continue
        r = row[key]
        h = hist.get(key, {})
        epochs = len(h.get("loss", [])) or "--"
        val = fmt(min(h["val_loss"]), 4) if h.get("val_loss") else "--"
        lines.append(f"{d} & {loss} & {CNN_PARAMS[d] / 1e6:.1f}M & {r.bpp:.3f} & {r.psnr_mean:.2f} & "
                     f"{r.ssim_mean:.3f} & {epochs} & {val} & {r.fit_seconds / 60:.0f} \\\\")
    write("table_ablation.tex", "\n".join(lines) + "\n")

    # ---------------- Table: every configuration (appendix) ----------------
    lines = []
    for r in allres.sort_values(["family", "method", "bpp"]).itertuples():
        label = r.label.replace("_", "\\_")
        lines.append(f"\\texttt{{{label}}} & {r.psnr_mean:.2f} & {r.ssim_mean:.3f} & {r.bpp:.3f} & "
                     f"{r.compression_ratio:.1f} & {r.model_bytes / 1024:.0f} & {r.ms_per_image:.1f} \\\\")
    write("table_all.tex", "\n".join(lines) + "\n")

    # ---------------- numbers quoted in the text ----------------
    macros = {}
    for r in allres.itertuples():
        macros[safe(r.label)] = r
    tex = []
    def m(name, val):
        tex.append(f"\\newcommand{{\\{name}}}{{{val}}}")
    m("nTrain", f"{len((RES / 'split_train.txt').read_text().splitlines()):,}")
    m("nTest", f"{len((RES / 'split_test.txt').read_text().splitlines()):,}")
    write("numbers.tex", "\n".join(tex) + "\n")

    # ---------------- Figure: rate-distortion ----------------
    OUT_FIG.mkdir(parents=True, exist_ok=True)
    styles = {"jpeg": ("k", "s", ":"), "dct": ("C0", "o", "-"), "wavelet": ("C1", "o", "-"),
              "svd": ("C2", "o", "-"), "pca": ("C4", "^", "--"), "kmeans": ("C5", "^", "--"),
              "cnn": ("C3", "*", "none")}
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    for ax, col, ylab in zip(axes, ["psnr_mean", "ssim_mean"], ["PSNR (dB)", "SSIM"]):
        for meth, (c, mk, ls) in styles.items():
            g = allres[allres.method == meth].sort_values("bpp")
            ax.plot(g["bpp"], g[col], color=c, marker=mk, linestyle=ls, markersize=9 if meth == "cnn" else 5,
                    label=METHOD_NAMES[meth])
        ax.set_xscale("log")
        ax.set_xlabel("rate (bits per pixel, log scale)")
        ax.set_ylabel(ylab)
        ax.grid(alpha=0.3, which="both")
    axes[0].legend(ncol=2, fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT_FIG / "rd_curves.pdf", bbox_inches="tight")
    plt.close(fig)

    # ---------------- Figure: qualitative grid ----------------
    test = np.load(RES / "test_samples.npy")
    cols = [("original", None)] + [(n.split(" (")[0].replace("$", ""), k) for k, n, _ in MAIN_ROWS]
    idx = [0, 1, 2, 3]
    fig, axes = plt.subplots(len(idx), len(cols), figsize=(1.6 * len(cols), 1.65 * len(idx)))
    for c, (title, key) in enumerate(cols):
        imgs = test if key is None else np.load(RES / f"recon_{safe(key)}.npy")
        for r_, i in enumerate(idx):
            ax = axes[r_, c]
            ax.imshow(imgs[i], cmap="gray", vmin=0, vmax=255)
            ax.set_xticks([]); ax.set_yticks([])
            if r_ == 0:
                ax.set_title(title.replace("CNN autoencoder", "CNN AE"), fontsize=8)
            if key is not None:
                ax.set_xlabel(f"{metrics.psnr(test[i], imgs[i]):.1f} dB", fontsize=7)
    fig.tight_layout(pad=0.3)
    fig.savefig(OUT_FIG / "qualitative.pdf", bbox_inches="tight", dpi=200)
    plt.close(fig)

    # ---------------- Figure: old (uint8) vs corrected PSNR ----------------
    fig, ax = plt.subplots(figsize=(4.6, 4.2))
    for j, (key, name, *_rest) in enumerate(MIDTERM):
        rec = np.load(RES / f"recon_{safe(key)}.npy")
        old = [10 * np.log10(255 ** 2 / max(np.mean((o - r_) ** 2), 1e-9)) for o, r_ in zip(test, rec)]
        new = [metrics.psnr(o, r_) for o, r_ in zip(test, rec)]
        ax.scatter(new, old, s=14, label=name.split(" (")[0].split("$")[0].strip(), color=f"C{j}")
    lim = [8, 45]
    ax.plot(lim, lim, "k--", lw=0.8, label="old = correct")
    ax.axhline(10 * np.log10(255 ** 2 / 255), color="r", lw=0.8, ls=":", label="floor of old formula (24.1 dB)")
    ax.set_xlim(lim); ax.set_ylim(lim)
    ax.set_xlabel("correct PSNR (dB, float64)")
    ax.set_ylabel("midterm PSNR (dB, uint8 arithmetic)")
    ax.legend(fontsize=7, loc="lower right")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(OUT_FIG / "psnr_bug.pdf", bbox_inches="tight")
    plt.close(fig)

    # ---------------- Figure: CNN training curves ----------------
    if hist:
        fig, ax = plt.subplots(figsize=(5.5, 3.6))
        for j, (key, d, loss, note) in enumerate(CNN_ROWS):
            if key not in hist:
                continue
            h = hist[key]
            lab = f"$d$={d}, {'MSE' if 'only' in loss else 'MSE+SSIM'}"
            ax.plot(range(1, len(h["loss"]) + 1), h["loss"], color=f"C{j}", label=lab + " (train)")
            if "val_loss" in h:
                ax.plot(range(1, len(h["val_loss"]) + 1), h["val_loss"], color=f"C{j}", ls="--")
        ax.set_xlabel("epoch"); ax.set_ylabel("loss (solid: train, dashed: validation)")
        ax.set_yscale("log")
        ax.grid(alpha=0.3, which="both"); ax.legend(fontsize=7)
        fig.tight_layout()
        fig.savefig(OUT_FIG / "cnn_training.pdf", bbox_inches="tight")
        plt.close(fig)
    print("figures in", OUT_FIG)


if __name__ == "__main__":
    main()
