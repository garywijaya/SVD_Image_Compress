import numpy as np
from PIL import Image
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import os
import time
import sys

# ─────────────────────────────────────────────────────────────────────────────
# SVD Ratios: fraction of singular values retained (not "compression level")
# Using 10%, 30%, 70% of the total singular values k = round(ratio * min(H,W))
# ─────────────────────────────────────────────────────────────────────────────
RATIOS = [0.10, 0.30, 0.70]
DEFAULT_OUTPUT_DIR = "svd_results"


# ─────────────────────────────────────────────────────────────────────────────
# Utility
# ─────────────────────────────────────────────────────────────────────────────
def line(char="=", n=65):
    print(char * n)


def title():
    line()
    print("  IMAGE COMPRESSION USING SINGULAR VALUE DECOMPOSITION (SVD)")
    print("  Linear Algebra Demonstration")
    line()


def ask_image_path():
    while True:
        path = input("Enter image file name / path: ").strip().strip('"').strip("'")
        if path == "":
            print("File name cannot be empty.\n")
            continue
        if os.path.exists(path):
            return path
        print(f"  File '{path}' not found.")
        print("  Make sure the image is in the same folder, or enter the full path.\n")


def ask_output_dir():
    folder = input(f"Output folder name [{DEFAULT_OUTPUT_DIR}]: ").strip()
    if folder == "":
        folder = DEFAULT_OUTPUT_DIR
    os.makedirs(folder, exist_ok=True)
    return folder


def ask_show_plot():
    while True:
        choice = input("Display comparison plot? [y/n]: ").strip().lower()
        if choice in ["y", "yes"]:
            return True
        if choice in ["n", "no"]:
            return False
        print("Please enter y or n.\n")


def safe_filename(path):
    name = os.path.splitext(os.path.basename(path))[0]
    return "".join(c if c.isalnum() or c in "-_" else "_" for c in name)


# ─────────────────────────────────────────────────────────────────────────────
# Image I/O
# ─────────────────────────────────────────────────────────────────────────────
def load_image(path):
    """Load image as float64 numpy array (H x W x 3)."""
    img = Image.open(path).convert("RGB")
    return np.array(img, dtype=np.float64), img


# ─────────────────────────────────────────────────────────────────────────────
# SVD Core — mathematically correct truncated SVD
# ─────────────────────────────────────────────────────────────────────────────
def svd_compress_channel(channel: np.ndarray, k: int):
    """
    Truncated SVD compression of a single 2-D channel.

    Given channel A (m × n):
        A ≈ A_k = U_k  Σ_k  V_k^T
    where U_k is m×k, Σ_k is k×k diagonal, V_k^T is k×n.

    Parameters
    ----------
    channel : 2-D float array (m × n)
    k       : number of singular values / vectors to retain

    Returns
    -------
    reconstructed : 2-D float array (m × n)
    S             : full array of singular values (for energy analysis)
    """
    U, S, Vt = np.linalg.svd(channel, full_matrices=False)
    # Truncate to rank-k approximation
    A_k = (U[:, :k] * S[:k]) @ Vt[:k, :]   # equivalent to U[:,:k] @ diag(S[:k]) @ Vt[:k,:]
    return A_k, S


def compress_image(img_array: np.ndarray, k: int):
    """
    Compress all 3 RGB channels independently using rank-k SVD.

    Returns
    -------
    compressed : uint8 array (H × W × 3)
    sv_list    : list of 3 singular-value arrays [S_R, S_G, S_B]
    """
    H, W, _ = img_array.shape
    compressed = np.zeros_like(img_array)
    sv_list = []

    for ch in range(3):
        recon, S = svd_compress_channel(img_array[:, :, ch], k)
        compressed[:, :, ch] = recon
        sv_list.append(S)

    compressed = np.clip(compressed, 0, 255).astype(np.uint8)
    return compressed, sv_list


# ─────────────────────────────────────────────────────────────────────────────
# Quality Metrics
# ─────────────────────────────────────────────────────────────────────────────
def compute_psnr(original: np.ndarray, compressed: np.ndarray):
    """
    Peak Signal-to-Noise Ratio (PSNR) in dB.

        MSE  = (1 / MN) Σ [I(i,j) - Î(i,j)]²
        PSNR = 10 · log₁₀(MAX² / MSE)   where MAX = 255

    Higher PSNR → better quality (> 30 dB is generally acceptable).
    """
    mse = np.mean((original.astype(np.float64) - compressed.astype(np.float64)) ** 2)
    if mse == 0:
        return float("inf"), 0.0
    psnr = 10 * np.log10(255 ** 2 / mse)
    return round(psnr, 2), round(mse, 4)


def energy_retained(S: np.ndarray, k: int) -> float:
    """
    Fraction of total Frobenius energy captured by rank-k approximation.

        E(k) = (Σᵢ₌₁ᵏ σᵢ²) / (Σᵢ₌₁ⁿ σᵢ²)  × 100 %

    This follows directly from the Eckart–Young theorem:
    the rank-k truncated SVD minimises the Frobenius-norm error,
    and the retained energy quantifies how much of the original
    information is preserved.
    """
    return round(np.sum(S[:k] ** 2) / np.sum(S ** 2) * 100, 4)


def theoretical_compression_ratio(H: int, W: int, k: int) -> float:
    """
    Theoretical storage ratio for the rank-k SVD representation
    compared to the raw (uncompressed) channel.

    Raw storage per channel        : H × W  values
    SVD storage per channel        : H×k  +  k  +  k×W
                                   = k(H + W + 1)

    Compression ratio CR = k(H + W + 1) / (H × W)

    CR < 1  means the SVD representation is smaller than the raw channel.
    """
    svd_storage = k * (H + W + 1)
    raw_storage = H * W
    return round(svd_storage / raw_storage, 6)


def is_storage_efficient(H: int, W: int, k: int) -> bool:
    """Return True when SVD storage < raw storage, i.e. CR < 1."""
    return theoretical_compression_ratio(H, W, k) < 1.0


def breakeven_k(H: int, W: int) -> int:
    """
    Maximum k at which SVD still saves storage.
    Solve  k(H + W + 1) < H·W  →  k < H·W / (H + W + 1)
    """
    return int(H * W / (H + W + 1))


# ─────────────────────────────────────────────────────────────────────────────
# Report
# ─────────────────────────────────────────────────────────────────────────────
def save_report_txt(output_dir, image_path, results, shape):
    H, W, C = shape
    total_sv = min(H, W)
    bk = breakeven_k(H, W)
    path = os.path.join(output_dir, "svd_report.txt")

    with open(path, "w", encoding="utf-8") as f:
        f.write("SVD IMAGE COMPRESSION REPORT\n")
        f.write("=" * 65 + "\n\n")
        f.write(f"Image file          : {image_path}\n")
        f.write(f"Image size          : {W} x {H} pixels\n")
        f.write(f"Channels            : {C} (R, G, B)\n")
        f.write(f"Total singular vals : {total_sv}  (= min({H}, {W}))\n")
        f.write(f"Break-even k        : {bk}  "
                f"(SVD saves storage only when k < {bk})\n\n")

        for r in results:
            f.write(f"--- {int(r['ratio']*100)}% of singular values used  "
                    f"(k = {r['k']}) ---\n")
            f.write(f"  Energy retained (R) : {r['energy_r']} %\n")
            f.write(f"  Energy retained (G) : {r['energy_g']} %\n")
            f.write(f"  Energy retained (B) : {r['energy_b']} %\n")
            f.write(f"  PSNR                : {r['psnr']} dB\n")
            f.write(f"  MSE                 : {r['mse']}\n")
            f.write(f"  Theor. CR           : {r['cr']}  "
                    f"({'efficient' if r['cr'] < 1 else 'NOT efficient — k too large'})\n")
            f.write(f"  Compression time    : {r['time']} s\n")
            f.write(f"  Output file         : {r['path']}\n\n")

        f.write("Notes on Theoretical Compression Ratio (CR):\n")
        f.write("  CR = k(H + W + 1) / (H × W)\n")
        f.write("  CR < 1 → SVD representation is more compact than raw pixel data.\n")
        f.write("  CR ≥ 1 → storing SVD factors uses MORE space (no benefit).\n\n")
        f.write("Conclusion:\n")
        f.write("  A higher k retains more singular values, preserving more image\n")
        f.write("  detail (higher PSNR, higher energy). However, storage grows with k.\n")
        f.write("  The Eckart–Young theorem guarantees that the rank-k truncated SVD\n")
        f.write("  is the best possible rank-k approximation in Frobenius norm.\n")

    return path


def print_report(image_path, results, shape, output_dir, report_path):
    H, W, C = shape
    total_sv = min(H, W)
    bk = breakeven_k(H, W)

    print()
    line()
    print("COMPRESSION RESULTS")
    line()
    print(f"  Image file          : {image_path}")
    print(f"  Image size          : {W} x {H} pixels")
    print(f"  Total singular vals : {total_sv}")
    print(f"  Break-even k        : {bk}  (SVD saves space only when k < {bk})")

    for r in results:
        print()
        print(f"  [{int(r['ratio']*100)}% singular values used — k = {r['k']}]")
        line("-")
        print(f"  Energy retained  R  : {r['energy_r']} %")
        print(f"  Energy retained  G  : {r['energy_g']} %")
        print(f"  Energy retained  B  : {r['energy_b']} %")
        print(f"  PSNR                : {r['psnr']} dB")
        print(f"  MSE                 : {r['mse']}")
        eff = "✓ efficient" if r['cr'] < 1 else "✗ k > break-even (not storage-efficient)"
        print(f"  Theor. comp. ratio  : {r['cr']}  ({eff})")
        print(f"  Compression time    : {r['time']} s")
        print(f"  Output file         : {r['path']}")

    print()
    line()
    print(f"  Results saved in    : {output_dir}")
    print(f"  Text report         : {report_path}")
    line()


# ─────────────────────────────────────────────────────────────────────────────
# Visualisation
# ─────────────────────────────────────────────────────────────────────────────
def plot_comparison(img_array, results, output_dir):
    fig = plt.figure(figsize=(22, 13))
    fig.patch.set_facecolor("#0e0e0e")
    gs = gridspec.GridSpec(2, 4, figure=fig, hspace=0.45, wspace=0.28)

    # ── Row 0: images ──────────────────────────────────────────────────────
    images = [img_array.astype(np.uint8)] + [r["image"] for r in results]
    subtitles = ["Original (all SVs)"]
    for r in results:
        subtitles.append(
            f"{int(r['ratio']*100)}% SVs used  (k={r['k']})\n"
            f"PSNR = {r['psnr']} dB\n"
            f"Energy(R) = {r['energy_r']} %\n"
            f"CR = {r['cr']}"
        )

    for i in range(4):
        ax = fig.add_subplot(gs[0, i])
        ax.imshow(images[i])
        ax.set_title(subtitles[i], color="white", fontsize=9.5, pad=8,
                     linespacing=1.5)
        ax.axis("off")
        if i > 0:
            cr = results[i - 1]["cr"]
            color = "#4caf50" if cr < 1 else "#f44336"
            ax.set_xlabel(
                f"CR = {cr}  ({'efficient' if cr < 1 else 'not efficient'})",
                color=color, fontsize=8
            )

    # ── Row 1-left: singular value spectrum ────────────────────────────────
    ax_sv = fig.add_subplot(gs[1, :2])
    ax_sv.set_facecolor("#1a1a1a")
    S_r = results[-1]["sv"][0]
    n_sv = len(S_r)
    ax_sv.semilogy(np.arange(1, n_sv + 1), S_r, lw=1.6,
                   color="#90caf9", label="Singular values (R channel)")
    colors = ["#ffb74d", "#ce93d8", "#80cbc4"]
    for r, c in zip(results, colors):
        ax_sv.axvline(r["k"], ls="--", lw=1.3, color=c,
                      label=f"k={r['k']}  ({int(r['ratio']*100)}%)")
    ax_sv.set_title("Singular Value Spectrum (log scale)", color="white", fontsize=11)
    ax_sv.set_xlabel("Index i", color="#aaa")
    ax_sv.set_ylabel("σᵢ  (log scale)", color="#aaa")
    ax_sv.tick_params(colors="#aaa")
    ax_sv.spines[:].set_color("#333")
    ax_sv.legend(fontsize=8, facecolor="#111", labelcolor="white")

    # ── Row 1-right: cumulative energy curve ───────────────────────────────
    ax_en = fig.add_subplot(gs[1, 2:])
    ax_en.set_facecolor("#1a1a1a")
    cum_energy = np.cumsum(S_r ** 2) / np.sum(S_r ** 2) * 100
    ax_en.plot(np.arange(1, n_sv + 1), cum_energy, lw=2,
               color="#90caf9", label="Cumulative energy (R)")
    for r, c in zip(results, colors):
        ax_en.scatter([r["k"]], [r["energy_r"]], s=80, color=c, zorder=5)
        ax_en.annotate(
            f"  k={r['k']}\n  {r['energy_r']}%",
            (r["k"], r["energy_r"]),
            color=c, fontsize=8,
            xytext=(6, -18), textcoords="offset points"
        )
    ax_en.axhline(100, ls=":", lw=0.8, color="#555")
    ax_en.set_title("Cumulative Energy Retained vs. k", color="white", fontsize=11)
    ax_en.set_xlabel("k  (number of singular values retained)", color="#aaa")
    ax_en.set_ylabel("Energy retained (%)", color="#aaa")
    ax_en.tick_params(colors="#aaa")
    ax_en.spines[:].set_color("#333")
    ax_en.legend(fontsize=8, facecolor="#111", labelcolor="white")

    fig.suptitle(
        "Image Compression via Truncated SVD  —  Linear Algebra Demonstration",
        color="white", fontsize=15, fontweight="bold", y=0.98
    )

    out = os.path.join(output_dir, "svd_visualization.png")
    plt.savefig(out, dpi=150, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.show()
    print(f"\n  Visualization saved : {out}")


# ─────────────────────────────────────────────────────────────────────────────
# Main pipeline
# ─────────────────────────────────────────────────────────────────────────────
def run_compression(image_path, output_dir, show_plot):
    img_array, _ = load_image(image_path)
    H, W, C = img_array.shape
    total_sv = min(H, W)          # SVD gives min(H,W) singular values per channel
    base = safe_filename(image_path)

    print(f"\n  Image loaded   : {W} × {H} px,  {C} channels")
    print(f"  Singular values: {total_sv}  per channel  (= min({H},{W}))")
    print(f"  Break-even k   : {breakeven_k(H, W)}  "
          f"(SVD is storage-efficient only for k below this value)")

    results = []

    for ratio in RATIOS:
        k = max(1, round(total_sv * ratio))   # round, not int-truncate

        print(f"\n  Compressing with k = {k}  ({int(ratio*100)}% of {total_sv} singular values)...")

        t0 = time.perf_counter()
        compressed, sv_list = compress_image(img_array, k)
        elapsed = round(time.perf_counter() - t0, 3)

        psnr, mse = compute_psnr(img_array, compressed)
        e_r = energy_retained(sv_list[0], k)
        e_g = energy_retained(sv_list[1], k)
        e_b = energy_retained(sv_list[2], k)
        cr  = theoretical_compression_ratio(H, W, k)

        out_name = f"{base}_svd_{int(ratio*100)}pct.png"
        out_path = os.path.join(output_dir, out_name)
        Image.fromarray(compressed).save(out_path)

        results.append({
            "ratio":    ratio,
            "k":        k,
            "energy_r": e_r,
            "energy_g": e_g,
            "energy_b": e_b,
            "psnr":     psnr,
            "mse":      mse,
            "cr":       cr,
            "time":     elapsed,
            "image":    compressed,
            "sv":       sv_list,
            "path":     out_path,
        })

    report_path = save_report_txt(output_dir, image_path, results, img_array.shape)
    print_report(image_path, results, img_array.shape, output_dir, report_path)

    if show_plot:
        plot_comparison(img_array, results, output_dir)


def main():
    title()
    try:
        image_path = ask_image_path()
        output_dir = ask_output_dir()
        show_plot  = ask_show_plot()
        run_compression(image_path, output_dir, show_plot)
        print("\n  Done.\n")
    except KeyboardInterrupt:
        print("\n  Interrupted by user.")
        sys.exit()
    except Exception as e:
        print(f"\n  Error: {e}")
        print("  Check that the image path is valid and required libraries are installed.")
        print("  Install with:  pip install numpy pillow matplotlib")


if __name__ == "__main__":
    main()
