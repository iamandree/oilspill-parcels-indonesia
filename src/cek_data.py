"""Cek cepat data arus CMEMS dan angin ERA5 hasil unduhan.

Jalankan dari folder utama projek:  python src/cek_data.py
Hasil: ringkasan angka di terminal dan gambar figures/cek_data_arus_angin.png
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import xarray as xr

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
FIG = ROOT / "figures"
FIG.mkdir(exist_ok=True)

SEASONS = {
    "musim_barat_2024-01": "Musim barat (Jan 2024)",
    "musim_timur_2024-07": "Musim timur (Jul 2024)",
}


def time_name(da):
    for name in ("time", "valid_time"):
        if name in da.dims:
            return name
    raise KeyError(f"Dimensi waktu tidak ketemu, dimensi yang ada: {da.dims}")


def load_current(label):
    ds = xr.open_dataset(DATA / f"cmems_arus_{label}.nc")
    u, v = ds["uo"], ds["vo"]
    if "depth" in u.dims:
        u, v = u.isel(depth=0), v.isel(depth=0)
    return u, v


def load_wind(label):
    ds = xr.open_dataset(DATA / f"era5_angin_{label}.nc")
    u, v = ds["u10"], ds["v10"]
    for dim in ("number", "expver"):
        if dim in u.dims:
            u, v = u.mean(dim, skipna=True), v.mean(dim, skipna=True)
    return u, v


def ringkas(nama, u, v):
    t = time_name(u)
    speed = np.hypot(u, v)
    um, vm = float(u.mean(skipna=True)), float(v.mean(skipna=True))
    arah_menuju = (np.degrees(np.arctan2(um, vm)) + 360) % 360
    tmin = str(u[t].values.min())[:10]
    tmax = str(u[t].values.max())[:10]
    print(f"\n{nama}")
    print(f"  waktu      : {tmin} sampai {tmax} ({u.sizes[t]} langkah)")
    print(f"  ukuran grid: {u.sizes['latitude']} x {u.sizes['longitude']} (lat x lon)")
    print(f"  kosong (NaN): {float(u.isnull().mean()) * 100:.1f}%")
    print(f"  kecepatan  : rata-rata {float(speed.mean(skipna=True)):.2f} m/s, maks {float(speed.max(skipna=True)):.2f} m/s")
    print(f"  vektor rata-rata: u={um:.2f}, v={vm:.2f} m/s, menuju arah {arah_menuju:.0f} derajat dari utara")


def tambah_garis_pantai(ax):
    try:
        import cartopy.feature as cfeature

        ax.add_feature(cfeature.LAND, facecolor="#d9d4c7", zorder=2)
        ax.coastlines(resolution="50m", linewidth=0.6, zorder=3)
    except Exception as err:
        print(f"  (garis pantai dilewati: {err})")


def panel(fig, ax, u, v, judul, skip, label_cbar):
    t = time_name(u)
    speed = np.hypot(u, v).mean(t, skipna=True)
    um, vm = u.mean(t, skipna=True), v.mean(t, skipna=True)
    pm = ax.pcolormesh(speed["longitude"], speed["latitude"], speed, cmap="viridis", shading="auto")
    um_s = um.isel(latitude=slice(None, None, skip), longitude=slice(None, None, skip))
    vm_s = vm.isel(latitude=slice(None, None, skip), longitude=slice(None, None, skip))
    ax.quiver(um_s["longitude"], um_s["latitude"], um_s, vm_s, color="white", scale_units="inches", scale=3.0, width=0.002, zorder=4)
    tambah_garis_pantai(ax)
    ax.set_title(judul, fontsize=11)
    fig.colorbar(pm, ax=ax, shrink=0.8, label=label_cbar)


def main():
    try:
        import cartopy.crs as ccrs

        subplot_kw = {"projection": ccrs.PlateCarree()}
    except Exception:
        subplot_kw = {}

    fig, axes = plt.subplots(2, 2, figsize=(13, 9), subplot_kw=subplot_kw)

    for col, (label, nama) in enumerate(SEASONS.items()):
        uc, vc = load_current(label)
        uw, vw = load_wind(label)
        ringkas(f"Arus permukaan CMEMS, {nama}", uc, vc)
        ringkas(f"Angin 10 m ERA5, {nama}", uw, vw)
        panel(fig, axes[0, col], uc, vc, f"Arus permukaan, {nama}", 6, "Kecepatan rata-rata (m/s)")
        panel(fig, axes[1, col], uw, vw, f"Angin 10 m, {nama}", 2, "Kecepatan rata-rata (m/s)")

    for ax in axes.ravel():
        if hasattr(ax, "gridlines"):
            gl = ax.gridlines(draw_labels=True, linewidth=0.3, alpha=0.5)
            gl.top_labels = False
            gl.right_labels = False

    fig.suptitle("Cek data: arus (CMEMS) dan angin (ERA5), rata-rata satu bulan", fontsize=13)
    fig.tight_layout()
    out = FIG / "cek_data_arus_angin.png"
    fig.savefig(out, dpi=150)
    print(f"\nGambar tersimpan: {out}")


if __name__ == "__main__":
    main()
