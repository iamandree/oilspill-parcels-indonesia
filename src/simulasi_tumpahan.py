"""Simulasi sebaran partikel minyak dengan Parcels v4 (pendekatan Lagrange).

Gerak partikel tiap langkah waktu:
  dx/dt = u_arus(x, t) + windage * u_angin(x, t) + gerak acak (difusi)

Partikel yang masuk sel daratan ditandai mendarat (beached) dan berhenti bergerak.
Partikel yang keluar dari kotak data ditandai terpisah dan juga dihentikan.
Proses weathering (penguapan, emulsifikasi, dispersi) TIDAK dimodelkan.

Jalankan dari folder utama projek:  python src/simulasi_tumpahan.py
Hasil: data/hasil_<musim>.parquet dan ringkasan angka di terminal.
"""
from pathlib import Path

import numpy as np
import xarray as xr

import parcels

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"

# ---- Parameter simulasi (ubah di sini) ----
RELEASE_LON, RELEASE_LAT = 108.5, 5.0   # titik lepas hipotetis, bukan lokasi fasilitas nyata
N_PARTICLES = 500
SPREAD_DEG = 0.02                       # sebaran awal sekitar titik lepas, kira-kira 2 km
RUNTIME_DAYS = 14
DT = np.timedelta64(1, "h")             # langkah waktu simulasi
OUTPUT_DT = np.timedelta64(3, "h")      # interval simpan posisi
WINDAGE = 0.03                          # fraksi kecepatan angin 10 m yang mendorong minyak (asumsi)
KH = 10.0                               # difusivitas horizontal, m2/s (asumsi, uji sensitivitasnya)
SEED = 42

SEASONS = {
    "musim_barat_2024-01": "Musim barat (Jan 2024)",
    "musim_timur_2024-07": "Musim timur (Jul 2024)",
}


def set_cf_attrs(da):
    """Parcels butuh atribut CF pada koordinat. File CMEMS biasanya sudah punya, ini jaring pengaman."""
    da = da.copy()
    da["longitude"].attrs.update(units="degrees_east", axis="X", standard_name="longitude")
    da["latitude"].attrs.update(units="degrees_north", axis="Y", standard_name="latitude")
    da["time"].attrs.update(axis="T", standard_name="time")
    return da


def load_fields(label):
    """Siapkan arus, angin (di grid arus), dan mask daratan."""
    cur = xr.open_dataset(DATA / f"cmems_arus_{label}.nc")
    if "depth" in cur.dims:
        cur = cur.isel(depth=0, drop=True)

    wind = xr.open_dataset(DATA / f"era5_angin_{label}.nc")
    tname = "valid_time" if "valid_time" in wind.dims else "time"
    w = wind[["u10", "v10"]].drop_vars(["number", "expver"], errors="ignore").sortby("latitude")
    # rata-rata harian, supaya setara dengan arus CMEMS yang rata-rata harian (stempel jam 12:00)
    daily = w.resample({tname: "1D"}).mean()
    daily = daily.assign_coords({tname: daily[tname] + np.timedelta64(12, "h")}).rename({tname: "time"})
    daily = daily.interp(latitude=cur.latitude, longitude=cur.longitude, time=cur.time)

    DOMAIN.update(
        lon_min=float(cur.longitude.min()), lon_max=float(cur.longitude.max()),
        lat_min=float(cur.latitude.min()), lat_max=float(cur.latitude.max()),
    )
    ocean = cur["uo"].notnull().astype("float32")  # 1 = laut, 0 = darat
    fields = {
        "U": set_cf_attrs(cur["uo"].fillna(0)),
        "V": set_cf_attrs(cur["vo"].fillna(0)),
        "Uwind": set_cf_attrs(daily["u10"]),
        "Vwind": set_cf_attrs(daily["v10"]),
        "mask": set_cf_attrs(ocean),
    }
    return fields, cur.time.values[0]


def build_fieldset(fields):
    ds = parcels.convert.copernicusmarine_to_sgrid(fields=fields)
    fieldset = parcels.FieldSet.from_sgrid_conventions(ds)
    fieldset.add_constant_field("Kh_zonal", KH)
    fieldset.add_constant_field("Kh_meridional", KH)
    return fieldset


# status partikel: 0 = di laut, 1 = mendarat (masuk sel daratan), 2 = keluar dari kotak data
OilParticle = parcels.Particle.add_variable(parcels.Variable("status", dtype=np.int32, initial=0))
DOMAIN = {}  # batas kotak data, diisi di load_fields


@parcels.validate_kernel
def Windage(particles, fieldset):
    """Dorongan angin: sebagian kecil kecepatan angin 10 m ditambahkan ke gerak partikel."""
    uw = fieldset.Uwind[particles]
    vw = fieldset.Vwind[particles]
    deg2m = fieldset.U.grid.deg2m
    particles.dx += WINDAGE * uw * particles.dt / (deg2m * np.cos(np.deg2rad(particles.y)))
    particles.dy += WINDAGE * vw * particles.dt / deg2m


@parcels.validate_kernel
def Beaching(particles, fieldset):
    """Tandai partikel yang keluar kotak data atau masuk sel daratan, lalu hentikan geraknya."""
    keluar = (
        (particles.x <= DOMAIN["lon_min"]) | (particles.x >= DOMAIN["lon_max"])
        | (particles.y <= DOMAIN["lat_min"]) | (particles.y >= DOMAIN["lat_max"])
    )
    darat = (fieldset.mask[particles] < 0.5) & ~keluar
    status = np.where((particles.status == 0) & keluar, 2, particles.status)
    status = np.where((status == 0) & darat, 1, status)
    particles.status = status
    diam = status > 0
    particles.dx = np.where(diam, 0.0, particles.dx)
    particles.dy = np.where(diam, 0.0, particles.dy)


def run_season(label):
    fields, t0 = load_fields(label)
    fieldset = build_fieldset(fields)

    rng = np.random.default_rng(SEED)
    lon = RELEASE_LON + rng.normal(0, SPREAD_DEG, N_PARTICLES)
    lat = RELEASE_LAT + rng.normal(0, SPREAD_DEG, N_PARTICLES)
    pset = parcels.ParticleSet(
        fieldset=fieldset,
        pclass=OilParticle,
        t=np.full(N_PARTICLES, t0),
        z=np.zeros(N_PARTICLES),
        y=lat,
        x=lon,
    )

    out_path = DATA / f"hasil_{label}.parquet"
    output_file = parcels.ParticleFile(str(out_path), outputdt=OUTPUT_DT)
    np.random.seed(SEED)
    pset.execute(
        [parcels.kernels.AdvectionRK2, Windage, parcels.kernels.DiffusionUniformKh, Beaching],
        runtime=np.timedelta64(RUNTIME_DAYS, "D"),
        dt=DT,
        output_file=output_file,
        verbose_progress=False,
    )
    return out_path


def ringkas(nama, path):
    df = parcels.read_particlefile(str(path)).to_pandas()
    t0 = df["t"].min()
    df["hari"] = (df["t"] - t0) / np.timedelta64(1, "D")
    akhir = df[df["t"] == df["t"].max()]
    n = akhir["particle_id"].nunique()
    n_darat = int((akhir["status"] == 1).sum())
    n_keluar = int((akhir["status"] == 2).sum())
    n_laut = int((akhir["status"] == 0).sum())
    print(f"\n{nama}, hari ke-{RUNTIME_DAYS}")
    print(f"  partikel        : {n}")
    print(f"  mendarat        : {n_darat} ({n_darat / n * 100:.0f}%)")
    print(f"  keluar kotak data: {n_keluar} ({n_keluar / n * 100:.0f}%)")
    print(f"  masih di laut   : {n_laut} ({n_laut / n * 100:.0f}%)")
    pertama = df[df["status"] == 1].groupby("particle_id")["hari"].min()
    if len(pertama):
        print(f"  waktu sampai pantai: tercepat hari ke-{pertama.min():.1f}, median hari ke-{pertama.median():.1f}")
    laut = akhir[akhir["status"] == 0]
    if len(laut):
        dx = (laut["x"].mean() - RELEASE_LON) * 111.12 * np.cos(np.deg2rad(RELEASE_LAT))
        dy = (laut["y"].mean() - RELEASE_LAT) * 111.12
        arah = (np.degrees(np.arctan2(dx, dy)) + 360) % 360
        print(f"  yang masih di laut: pusat massa {np.hypot(dx, dy):.0f} km dari titik lepas, menuju arah {arah:.0f} derajat dari utara")
    if n_keluar > n * 0.1:
        print("  Catatan: lebih dari 10% partikel keluar kotak data, perbesar area unduhan atau pendekkan simulasi.")


def main():
    DATA.mkdir(exist_ok=True)
    for label, nama in SEASONS.items():
        print(f"Simulasi: {nama}")
        path = run_season(label)
        ringkas(nama, path)


if __name__ == "__main__":
    main()
