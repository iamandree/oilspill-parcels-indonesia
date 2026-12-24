"""Gambar hasil simulasi banyak tanggal lepas: peta peluang, fraksi mendarat per tanggal, dan sensitivitas.

Jalankan dari folder utama projek, setelah simulasi_banyak_tanggal.py selesai:
    python src/plot_peluang.py

Hasil:
    figures/peta_peluang_lewat.png        (peluang sel laut dilewati minyak, dua musim)
    figures/fraksi_mendarat_per_tanggal.png
    figures/sensitivitas_skenario.png     (hanya kalau simulasi dijalankan dengan --sensitivitas)
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import xarray as xr
from matplotlib.colors import ListedColormap

from simulasi_tumpahan import RELEASE_LAT, RELEASE_LON, SEASONS

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
FIG = ROOT / "figures"
FIG.mkdir(exist_ok=True)

LAND_COLOR = "#d9d4c7"
WARNA_MUSIM = {"musim_barat_2024-01": "#257de0", "musim_timur_2024-07": "#f47230"}

try:
    import cartopy.crs as ccrs

    SUBPLOT_KW = {"projection": ccrs.PlateCarree()}
except Exception:
    SUBPLOT_KW = {}


def load_land(label):
    cur = xr.open_dataset(DATA / f"cmems_arus_{label}.nc")
    if "depth" in cur.dims:
        cur = cur.isel(depth=0, drop=True)
    return cur.longitude.values, cur.latitude.values, cur["uo"].isel(time=0).isnull().values


def peta_peluang():
    peta = {l: xr.open_dataset(DATA / f"peluang_dasar_{l}.nc") for l in SEASONS}
    # batas gambar: sel yang pernah dilewati, ditambah ruang
    xs, ys = [RELEASE_LON], [RELEASE_LAT]
    for ds in peta.values():
        j, i = np.where(ds["peluang_lewat"].values > 0)
        xs += list(ds.longitude.values[i])
        ys += list(ds.latitude.values[j])
    pad = 0.6
    ext = (min(xs) - pad, max(xs) + pad, min(ys) - pad, max(ys) + pad)

    fig, axes = plt.subplots(1, 2, figsize=(12.5, 5.8), subplot_kw=SUBPLOT_KW)
    for ax, (label, nama) in zip(axes, SEASONS.items()):
        ds = peta[label]
        lon, lat, land = load_land(label)
        ax.pcolormesh(lon, lat, np.where(land, 1.0, np.nan), cmap=ListedColormap([LAND_COLOR]),
                      shading="auto", zorder=1)
        p = np.where(ds["peluang_lewat"].values > 0, ds["peluang_lewat"].values, np.nan)
        m = ax.pcolormesh(ds.longitude, ds.latitude, p, cmap="YlOrRd", vmin=0, vmax=1,
                          shading="auto", zorder=2)
        jd, idd = np.where(ds["partikel_mendarat"].values > 0)
        ax.plot(ds.longitude.values[idd], ds.latitude.values[jd], "x", color="black",
                markersize=6, markeredgewidth=1.4, zorder=5, label="sel tempat partikel mendarat")
        ax.plot(RELEASE_LON, RELEASE_LAT, marker="*", color="#257de0", markersize=14,
                markeredgecolor="white", markeredgewidth=0.8, linestyle="none", zorder=6,
                label="titik lepas (hipotetis)")
        if SUBPLOT_KW:
            try:
                ax.coastlines(resolution="50m", linewidth=0.6, zorder=3)
                gl = ax.gridlines(draw_labels=True, linewidth=0.3, alpha=0.5)
                gl.top_labels = False
                gl.right_labels = False
            except Exception as err:
                print(f"  (garis pantai dilewati: {err})")
        ax.set_xlim(ext[0], ext[1])
        ax.set_ylim(ext[2], ext[3])
        ax.set_title(nama, fontsize=12)
        fig.colorbar(m, ax=ax, shrink=0.8, pad=0.03, label="Peluang sel dilewati (dari semua tanggal lepas)")
    axes[0].legend(loc="lower left", fontsize=8, framealpha=0.9)
    fig.suptitle("Peluang sebaran minyak, 9 tanggal lepas per musim, 14 hari tiap lepasan", fontsize=13)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    out = FIG / "peta_peluang_lewat.png"
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print("Tersimpan:", out)


def fraksi_per_tanggal():
    t = pd.read_csv(DATA / "ringkasan_dasar.csv")
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), sharey=True)
    for ax, (label, nama) in zip(axes, SEASONS.items()):
        d = t[t["musim"] == label]
        ax.bar(d["hari_lepas"].astype(str), d["frac_darat"] * 100, color=WARNA_MUSIM[label])
        ax.set_title(nama, fontsize=12)
        ax.set_xlabel("Tanggal lepas")
        ax.grid(axis="y", alpha=0.3)
        ax.set_axisbelow(True)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
    axes[0].set_ylabel("Partikel mendarat dalam 14 hari (%)")
    fig.suptitle("Fraksi partikel mendarat menurut tanggal lepas (skenario dasar)", fontsize=13)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    out = FIG / "fraksi_mendarat_per_tanggal.png"
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print("Tersimpan:", out)


def sensitivitas():
    path = DATA / "ringkasan_semua_skenario.csv"
    if not path.exists():
        return
    t = pd.read_csv(path)
    if t["skenario"].nunique() < 2:
        print("Hanya satu skenario, gambar sensitivitas dilewati. Jalankan simulasi dengan --sensitivitas.")
        return
    urut = [s for s in ["windage0", "windage1", "dasar", "windage5", "kh1", "kh100"] if s in set(t["skenario"])]
    nama = {"windage0": "angin 0%", "windage1": "angin 1%", "dasar": "dasar\n(angin 3%, Kh 10)",
            "windage5": "angin 5%", "kh1": "Kh 1", "kh100": "Kh 100"}
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.4), sharey=True)
    for ax, (label, nm) in zip(axes, SEASONS.items()):
        d = t[t["musim"] == label].groupby("skenario")["frac_darat"].agg(["mean", "max"]).reindex(urut)
        x = np.arange(len(urut))
        ax.bar(x - 0.2, d["mean"] * 100, 0.4, color=WARNA_MUSIM[label], label="rata-rata semua tanggal")
        ax.bar(x + 0.2, d["max"] * 100, 0.4, color=WARNA_MUSIM[label], alpha=0.4, label="maksimum satu tanggal")
        ax.set_xticks(x)
        ax.set_xticklabels([nama[s] for s in urut], fontsize=8)
        ax.set_title(nm, fontsize=12)
        ax.grid(axis="y", alpha=0.3)
        ax.set_axisbelow(True)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        ax.legend(fontsize=8, frameon=False)
    axes[0].set_ylabel("Partikel mendarat dalam 14 hari (%)")
    fig.suptitle("Sensitivitas hasil terhadap windage dan difusivitas (Kh, m2/s)", fontsize=13)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    out = FIG / "sensitivitas_skenario.png"
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print("Tersimpan:", out)


if __name__ == "__main__":
    peta_peluang()
    fraksi_per_tanggal()
    sensitivitas()
