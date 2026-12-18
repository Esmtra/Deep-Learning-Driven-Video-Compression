"""Run the full comparison described in a config file and save tables + figures.

Examples (from the project root):
    python scripts/run_benchmark.py --config configs/default.yaml
    python scripts/run_benchmark.py --config configs/quick.yaml --skip cnn
    python scripts/run_benchmark.py --synthetic            # no dataset needed (sanity check)
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))  # lets the script run without `pip install -e .`

from imgcompress import data, visualization  # noqa: E402
from imgcompress.evaluation import run_benchmark, save_results  # noqa: E402


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", default=str(ROOT / "configs" / "default.yaml"))
    p.add_argument("--only", nargs="*", help="run only these method names (e.g. dct svd)")
    p.add_argument("--skip", nargs="*", default=[], help="skip these method names (e.g. cnn)")
    p.add_argument("--synthetic", action="store_true", help="use generated images instead of the dataset")
    p.add_argument("--out", help="override the output directory")
    return p.parse_args()


def _safe(label: str) -> str:
    """File-name-safe version of a method label, e.g. 'svd(k=40)' -> 'svd_k40'."""
    return label.replace(" ", "").replace("(", "_").replace(")", "").replace(",", "_").replace("=", "")


def split_paths(d: dict) -> tuple[list[Path], list[Path]]:
    """Train/test file lists: either two folders, or one folder split with a fixed seed."""
    if "image_dir" in d:
        train_all, test_all = data.train_test_split(data.list_images(ROOT / d["image_dir"]),
                                                    d["test_size"], seed=d["seed"])
    else:
        train_all, test_all = data.list_images(ROOT / d["train_dir"]), data.list_images(ROOT / d["test_dir"])
    return (data.sample_paths(train_all, d.get("n_train"), seed=d["seed"]),
            data.sample_paths(test_all, d.get("n_test"), seed=d["seed"] + 1))


def main() -> None:
    args = parse_args()
    cfg = yaml.safe_load(Path(args.config).read_text())
    d = cfg["data"]
    size = tuple(d["image_size"])

    if args.synthetic:
        train = data.synthetic_images(64, size=64, seed=d["seed"])
        test = data.synthetic_images(16, size=64, seed=d["seed"] + 1)
    else:
        train_paths, test_paths = split_paths(d)
        train = data.load_images(train_paths, size)
        test = data.load_images(test_paths, size)
    print(f"[data] train {train.shape}, test {test.shape}")

    specs = [s for s in cfg["methods"]
             if (not args.only or s["name"] in args.only) and s["name"] not in args.skip]
    results = run_benchmark(specs, test, train)

    out = Path(args.out or ROOT / cfg["output"]["dir"])
    df = save_results(results, out, config=cfg)
    if not args.synthetic:  # record exactly which files were used
        (out / "split_train.txt").write_text("\n".join(p.name for p in train_paths))
        (out / "split_test.txt").write_text("\n".join(p.name for p in test_paths))

    histories = {r.compressor.label: r.compressor.history for r in results if getattr(r.compressor, "history", None)}
    if histories:
        (out / "training_history.json").write_text(json.dumps(histories, indent=2))
    np.save(out / "test_samples.npy", test[:12])
    for r in results:  # small sample of reconstructions, for re-making figures later
        np.save(out / f"recon_{_safe(r.compressor.label)}.npy", r.reconstructions[:12])

    n = min(cfg["output"].get("n_samples", 6), len(test))
    fig_dir = out / "figures"
    visualization.show_grid(list(test[:n]), save_to=fig_dir / "originals.png", show=False)
    for r in results:
        visualization.show_grid(list(r.reconstructions[:n]), save_to=fig_dir / f"samples_{_safe(r.compressor.label)}.png",
                                show=False)
    # one comparison grid using the first setting of each method
    # (specs marked `compare: true` in the config, otherwise the first setting of each method)
    first = {}
    marked = [r for r, sp in zip(results, specs) if sp.get("compare")]
    for r in marked or results:
        first.setdefault(r.compressor.name, r.reconstructions)
    visualization.compare_methods(test, first, indices=range(min(3, len(test))),
                                  save_to=fig_dir / "comparison.png", show=False)
    visualization.plot_bars(df, save_to=fig_dir / "bars.png", show=False)
    visualization.plot_rate_distortion(df, "psnr_mean", save_to=fig_dir / "rd_psnr.png", show=False)
    visualization.plot_rate_distortion(df, "ssim_mean", save_to=fig_dir / "rd_ssim.png", show=False)

    cols = ["label", "psnr_mean", "ssim_mean", "bpp", "compression_ratio", "space_saving_pct", "ms_per_image"]
    print("\n" + df[cols].round(3).to_string(index=False))
    print(f"\nSaved results and figures to {out}")


if __name__ == "__main__":
    main()
