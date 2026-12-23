"""Unduh data arus (CMEMS) dan angin (ERA5) untuk simulasi sebaran tumpahan minyak.

Lokasi: Laut Natuna. Dua periode musim, satu bulan per musim, supaya ukuran file kecil.
Simpan file ini di folder src/ dan jalankan dari folder utama projek:

    python src/download_data.py

Prasyarat:
- Sudah login: copernicusmarine login
- File ~/.cdsapirc berisi url dan token CDS, dan syarat dataset ERA5 sudah diterima
"""
import calendar
from pathlib import Path

import cdsapi
import copernicusmarine

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
DATA_DIR.mkdir(exist_ok=True)

# Kotak area unduhan (derajat). Ini perkiraan awal untuk Laut Natuna,
# cek dan sesuaikan setelah datanya diplot di peta.
LON_MIN, LON_MAX = 103.0, 113.0
LAT_MIN, LAT_MAX = 0.0, 8.0
PAD = 0.5  # area ERA5 dibuat sedikit lebih luas karena grid-nya lebih kasar (0,25 derajat)

# Satu bulan per musim: (tahun, bulan)
PERIODS = {
    "musim_barat_2024-01": (2024, 1),  # Des-Feb, angin dominan dari timur laut
    "musim_timur_2024-07": (2024, 7),  # Jun-Agu, angin dominan dari barat daya
}

CURRENT_DATASET = "cmems_mod_glo_phy_my_0.083deg_P1D-m"  # arus harian rata-rata, 1/12 derajat
DRY_RUN = False  # ubah ke True untuk cek permintaan CMEMS tanpa mengunduh


def month_bounds(year, month):
    last_day = calendar.monthrange(year, month)[1]
    return f"{year}-{month:02d}-01", f"{year}-{month:02d}-{last_day:02d}", last_day


def download_current(label, year, month):
    out_name = f"cmems_arus_{label}.nc"
    if (DATA_DIR / out_name).exists():
        print(f"Lewati {out_name}, sudah ada")
        return
    start, end, _ = month_bounds(year, month)
    print(f"Unduh arus CMEMS: {label} ({start} sampai {end})")
    copernicusmarine.subset(
        dataset_id=CURRENT_DATASET,
        variables=["uo", "vo"],
        minimum_longitude=LON_MIN,
        maximum_longitude=LON_MAX,
        minimum_latitude=LAT_MIN,
        maximum_latitude=LAT_MAX,
        start_datetime=f"{start}T00:00:00",
        end_datetime=f"{end}T23:59:59",
        minimum_depth=0,
        maximum_depth=1,  # lapisan permukaan saja
        output_directory=str(DATA_DIR),
        output_filename=out_name,
        dry_run=DRY_RUN,
    )


def download_wind(label, year, month):
    out_path = DATA_DIR / f"era5_angin_{label}.nc"
    if out_path.exists():
        print(f"Lewati {out_path.name}, sudah ada")
        return
    _, _, last_day = month_bounds(year, month)
    print(f"Unduh angin ERA5: {label}")
    request = {
        "product_type": ["reanalysis"],
        "variable": ["10m_u_component_of_wind", "10m_v_component_of_wind"],
        "year": [str(year)],
        "month": [f"{month:02d}"],
        "day": [f"{d:02d}" for d in range(1, last_day + 1)],
        "time": [f"{h:02d}:00" for h in range(0, 24, 3)],  # tiap 3 jam supaya file kecil
        "data_format": "netcdf",
        "download_format": "unarchived",
        "area": [LAT_MAX + PAD, LON_MIN - PAD, LAT_MIN - PAD, LON_MAX + PAD],  # N, W, S, E
    }
    client = cdsapi.Client()
    client.retrieve("reanalysis-era5-single-levels", request, str(out_path))


def main():
    for label, (year, month) in PERIODS.items():
        try:
            download_current(label, year, month)
        except Exception as err:
            print(f"Gagal unduh arus {label}: {err}")
        if DRY_RUN:
            continue
        try:
            download_wind(label, year, month)
        except Exception as err:
            print(f"Gagal unduh angin {label}: {err}")

    print("\nFile di folder data:")
    for f in sorted(DATA_DIR.glob("*.nc")):
        print(f"  {f.name}  {f.stat().st_size / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
