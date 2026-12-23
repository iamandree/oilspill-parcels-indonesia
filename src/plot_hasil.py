"""Buat gambar sebaran dan animasi dari hasil simulasi partikel.

Jalankan dari folder utama projek, setelah simulasi_tumpahan.py selesai:
    python src/plot_hasil.py

Hasil:
    figures/sebaran_partikel_snapshot.png   (posisi partikel hari ke-0, 3, 7, 14)
    figures/animasi_sebaran.gif             (animasi dua musim berdampingan)
    figures/animasi_sebaran.mp4             (hanya kalau ffmpeg terpasang)
"""
import shutil
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import xarray as xr
from matplotlib.animation import FFMpegWriter, FuncAnimation, PillowWriter
from matplotlib.colors import ListedColormap

import parcels
from simulasi_tumpahan import RELEASE_LAT, RELEASE_LON, RUNTIME_DAYS, SEASONS

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
FIG = ROOT / "figures"
FIG.mkdir(exist_ok=True)

SNAPSHOT_DAYS = [0, 3, 7, 14]
C_LAUT, C_DARAT, C_KELUAR = "#f47230", "#ec4647", "#878787"
LAND_COLOR = "#d9d4c7"

try:
    import cartopy.crs as ccrs

    SUBPLOT_KW = {"projection": ccrs.PlateCarree()}
except Exception:
    SUBPLOT_KW = {}


def load_result(label):
    df = parcels.read_particlefile(str(DATA / f"hasil_{label}.parquet")).to_pandas()
    df = df.sort_values(["t", "particle_id"]).reset_index(drop=True)
    df["hari"] = (df["t"] - df["t"].min()) / np.timedelta64(1, "D")
    return df


def load_land(label):
    cur = xr.open_dataset(DATA / f"cmems_arus_{label}.nc")
    if "depth" in cur.dims:
        cur = cur.isel(depth=0, drop=True)
    land = cur["uo"].isel(time=0).isnull().values
    return cur.longitude.values, cur.latitude.values, land


def draw_base(ax, land_data, extent):
    lon, lat, land = land_data
    cmap = ListedColormap([LAND_COLOR])
    ax.pcolormesh(lon, lat, np.where(land, 1.0, np.nan), cmap=cmap, shading="auto", zorder=1)
    if SUBPLOT_KW:
        try:
            ax.coastlines(resolution="50m", linewidth=0.6, zorder=3)
            gl = ax.gridlines(draw_labels=True, linewidth=0.3, alpha=0.5)
            gl.top_labels = False
            gl.right_labels = False
        except Exception as err:
            print(f"  (garis pantai dilewati: {err})")
    ax.set_xlim(extent[0], extent[1])
    ax.set_ylim(extent[2], extent[3])
    ax.plot(RELEASE_LON, RELEASE_LAT, marker="*", color="#257de0", markersize=13,
            markeredgecolor="white", markeredgewidth=0.8, linestyle="none", zorder=6)


def compute_extent(results):
    xs = np.concatenate([r["x"].to_numpy() for r in results.values()])
    ys = np.concatenate([r["y"].to_numpy() for r in results.values()])
    pad = 0.8
    return (min(xs.min(), RELEASE_LON) - pad, max(xs.max(), RELEASE_LON) + pad,
            min(ys.min(), RELEASE_LAT) - pad, max(ys.max(), RELEASE_LAT) + pad)


def snapshot_figure(results, lands, extent):
    fig, axes = plt.subplots(1, len(results), figsize=(6.5 * len(results), 6), subplot_kw=SUBPLOT_KW)
    axes = np.atleast_1d(axes)
    colors = plt.cm.viridis(np.linspace(0.0, 0.85, len(SNAPSHOT_DAYS)))
    for ax, (label, df) in zip(axes, results.items()):
        draw_base(ax, lands[label], extent)
        for d, c in zip(SNAPSHOT_DAYS, colors):
            s = df[np.isclose(df["hari"], d)]
            ax.scatter(s["x"], s["y"], s=7, color=c, alpha=0.75, label=f"Hari ke-{d}", zorder=4)
        akhir = df[np.isclose(df["hari"], df["hari"].max())]
        n = akhir["particle_id"].nunique()
        n_darat = int((akhir["status"] == 1).sum())
        mendarat = akhir[akhir["status"] == 1]
        if len(mendarat):
            ax.scatter(mendarat["x"], mendarat["y"], s=26, marker="x", color=C_DARAT,
                       label="Mendarat", zorder=5)
        ax.set_title(f"{SEASONS[label]}\nmendarat {n_darat} dari {n} partikel pada hari ke-{RUNTIME_DAYS}", fontsize=11)
        ax.legend(loc="upper right", fontsize=9, framealpha=0.9)
    fig.suptitle("Simulasi sebaran partikel minyak (hipotetis), titik lepas ditandai bintang biru", fontsize=13)
    fig.tight_layout()
    out = FIG / "sebaran_partikel_snapshot.png"
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print(f"Gambar tersimpan: {out}")


def animation_figure(results, lands, extent):
    labels = list(results)
    frames = {}
    for label, df in results.items():
        n = df["particle_id"].nunique()
        t = df["t"].nunique()
        assert len(df) == n * t, "Jumlah partikel berubah antar waktu, animasi ini mengharapkan semua partikel tetap ada"
        frames[label] = {
            "x": df["x"].to_numpy().reshape(t, n),
            "y": df["y"].to_numpy().reshape(t, n),
            "s": df["status"].to_numpy().reshape(t, n),
            "hari": df["hari"].to_numpy().reshape(t, n)[:, 0],
        }
    n_frames = min(f["x"].shape[0] for f in frames.values())

    fig, axes = plt.subplots(1, len(labels), figsize=(5.6 * len(labels), 5.4), subplot_kw=SUBPLOT_KW)
    axes = np.atleast_1d(axes)
    scatters, titles = {}, {}
    for ax, label in zip(axes, labels):
        draw_base(ax, lands[label], extent)
        scatters[label] = ax.scatter([], [], s=8, zorder=4)
        titles[label] = ax.set_title("", fontsize=11)
    fig.suptitle("Simulasi sebaran partikel minyak (hipotetis)", fontsize=12)
    fig.tight_layout()

    def update(i):
        for label in labels:
            f = frames[label]
            sc = scatters[label]
            sc.set_offsets(np.column_stack([f["x"][i], f["y"][i]]))
            warna = np.where(f["s"][i] == 1, C_DARAT, np.where(f["s"][i] == 2, C_KELUAR, C_LAUT))
            sc.set_color(warna)
            n_darat = int((f["s"][i] == 1).sum())
            titles[label].set_text(f"{SEASONS[label]}\nHari ke-{f['hari'][i]:.1f}, mendarat {n_darat}")
        return list(scatters.values())

    anim = FuncAnimation(fig, update, frames=n_frames, interval=100, blit=False)
    gif = FIG / "animasi_sebaran.gif"
    anim.save(gif, writer=PillowWriter(fps=10), dpi=90)
    print(f"Animasi tersimpan: {gif} ({gif.stat().st_size / 1e6:.1f} MB)")
    if shutil.which("ffmpeg"):
        try:
            mp4 = FIG / "animasi_sebaran.mp4"
            anim.save(mp4, writer=FFMpegWriter(fps=10), dpi=110)
            print(f"Animasi tersimpan: {mp4} ({mp4.stat().st_size / 1e6:.1f} MB)")
        except Exception as err:
            print(f"MP4 gagal dibuat: {err}")
    else:
        print("ffmpeg tidak ditemukan, MP4 dilewati (GIF tetap dibuat)")
    plt.close(fig)


def main():
    results = {label: load_result(label) for label in SEASONS}
    lands = {label: load_land(label) for label in SEASONS}
    extent = compute_extent(results)
    snapshot_figure(results, lands, extent)
    animation_figure(results, lands, extent)


if __name__ == "__main__":
    main()
