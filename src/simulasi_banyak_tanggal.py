"""Simulasi tumpahan minyak dengan BANYAK tanggal lepas, supaya hasilnya berupa peluang, bukan satu kasus.

Ide: satu simulasi hanya menjawab "kalau tumpah di tanggal X". Dengan melepas partikel di banyak tanggal
(tiap 2 hari selama 17 hari pertama tiap bulan, tiap run 14 hari), kita dapat:
  1. peluang kejadian mendarat (berapa dari semua tanggal lepas yang ada partikel mendarat)
  2. sebaran waktu sampai pantai
  3. peta peluang sel laut dilewati minyak
  4. (opsional) uji sensitivitas windage dan Kh

Memakai fungsi, kernel, dan parameter dasar dari simulasi_tumpahan.py (file itu tidak diubah).

Jalankan dari folder utama projek:
  python src/simulasi_banyak_tanggal.py                  (skenario dasar saja, beberapa menit)
  python src/simulasi_banyak_tanggal.py --sensitivitas   (plus variasi windage dan Kh, lebih lama)
Hasil: data/ringkasan_<skenario>.csv, data/peluang_<skenario>.nc, dan angka ringkasan di terminal.
"""
import argparse
import logging
import tempfile
import uuid
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

import parcels
import simulasi_tumpahan as sim

DATA = sim.DATA
for _nama in ("parcels", "parcels._logger"):
    logging.getLogger(_nama).setLevel(logging.WARNING)

# Tanggal lepas: indeks hari ke-0, 2, ..., 16 dari data 31 hari (run 14 hari masih muat di dalam data)
HARI_LEPAS = list(range(0, 17, 2))

# Skenario: (windage, Kh). Skenario dasar harus ada di urutan pertama.
SKENARIO = {
    "dasar": (0.03, 10.0),
    "windage0": (0.0, 10.0),
    "windage1": (0.01, 10.0),
    "windage5": (0.05, 10.0),
    "kh1": (0.03, 1.0),
    "kh100": (0.03, 100.0),
}

# sel grid untuk peta peluang: pakai grid arus 1/12 derajat
RES = 1 / 12


def jalankan_satu(fieldset, t_lepas, tmpdir):
    """Satu lepasan: 500 partikel pada waktu t_lepas, hasil dibaca kembali sebagai DataFrame."""
    rng = np.random.default_rng(sim.SEED)
    lon = sim.RELEASE_LON + rng.normal(0, sim.SPREAD_DEG, sim.N_PARTICLES)
    lat = sim.RELEASE_LAT + rng.normal(0, sim.SPREAD_DEG, sim.N_PARTICLES)
    pset = parcels.ParticleSet(
        fieldset=fieldset,
        pclass=sim.OilParticle,
        t=np.full(sim.N_PARTICLES, t_lepas),
        z=np.zeros(sim.N_PARTICLES),
        y=lat,
        x=lon,
    )
    path = Path(tmpdir) / f"run_{uuid.uuid4().hex[:8]}.parquet"
    output_file = parcels.ParticleFile(str(path), outputdt=sim.OUTPUT_DT)
    np.random.seed(sim.SEED)
    pset.execute(
        [parcels.kernels.AdvectionRK2, sim.Windage, parcels.kernels.DiffusionUniformKh, sim.Beaching],
        runtime=np.timedelta64(sim.RUNTIME_DAYS, "D"),
        dt=sim.DT,
        output_file=output_file,
        verbose_progress=False,
    )
    df = parcels.read_particlefile(str(path)).to_pandas()
    return df


def ringkas_satu(df):
    """Angka ringkas satu lepasan dan sel grid yang dilewati."""
    t0 = df["t"].min()
    df = df.assign(hari=(df["t"] - t0) / np.timedelta64(1, "D"))
    akhir = df[df["t"] == df["t"].max()]
    n = akhir["particle_id"].nunique()
    pertama = df[df["status"] == 1].groupby("particle_id")["hari"].min()
    laut = df[df["status"] == 0]
    ix = np.floor((laut["x"].values - sim.DOMAIN["lon_min"]) / RES).astype(int)
    iy = np.floor((laut["y"].values - sim.DOMAIN["lat_min"]) / RES).astype(int)
    sel_lewat = set(zip(iy.tolist(), ix.tolist()))
    # sel tempat partikel mendarat (posisi saat pertama kali berstatus 1)
    darat = df[df["status"] == 1].sort_values("hari").groupby("particle_id").first()
    jx = np.floor((darat["x"].values - sim.DOMAIN["lon_min"]) / RES).astype(int)
    jy = np.floor((darat["y"].values - sim.DOMAIN["lat_min"]) / RES).astype(int)
    return {
        "n": n,
        "frac_darat": (akhir["status"] == 1).sum() / n,
        "frac_keluar": (akhir["status"] == 2).sum() / n,
        "hari_tercepat": float(pertama.min()) if len(pertama) else np.nan,
        "hari_median": float(pertama.median()) if len(pertama) else np.nan,
    }, sel_lewat, list(zip(jy.tolist(), jx.tolist()))


def jalankan_skenario(nama_skenario, windage, kh):
    sim.WINDAGE = windage   # dibaca kernel Windage saat dijalankan
    sim.KH = kh             # dibaca build_fieldset saat membuat fieldset
    baris = []
    peta = {}
    for label, nama_musim in sim.SEASONS.items():
        fields, _ = sim.load_fields(label)
        fieldset = sim.build_fieldset(fields)
        waktu = fields["U"].time.values
        ny = len(fields["U"].latitude)
        nx = len(fields["U"].longitude)
        lewat = np.zeros((ny, nx))
        mendarat = np.zeros((ny, nx))
        n_lepas = 0
        with tempfile.TemporaryDirectory() as tmp:
            for k in HARI_LEPAS:
                df = jalankan_satu(fieldset, waktu[k], tmp)
                r, sel_lewat, sel_darat = ringkas_satu(df)
                r.update(skenario=nama_skenario, musim=label, hari_lepas=k + 1)
                baris.append(r)
                for (j, i) in sel_lewat:
                    if 0 <= j < ny and 0 <= i < nx:
                        lewat[j, i] += 1
                for (j, i) in sel_darat:
                    if 0 <= j < ny and 0 <= i < nx:
                        mendarat[j, i] += 1
                n_lepas += 1
                print(f"  {nama_skenario} | {nama_musim} | lepas tgl {k + 1:2d}: "
                      f"mendarat {r['frac_darat'] * 100:4.1f}%, keluar {r['frac_keluar'] * 100:4.1f}%")
        peta[label] = xr.Dataset(
            {
                "peluang_lewat": (("latitude", "longitude"), lewat / n_lepas),
                "partikel_mendarat": (("latitude", "longitude"), mendarat),
            },
            coords={"latitude": fields["U"].latitude.values, "longitude": fields["U"].longitude.values},
        )
    tabel = pd.DataFrame(baris)
    tabel.to_csv(DATA / f"ringkasan_{nama_skenario}.csv", index=False)
    for label, ds in peta.items():
        ds.to_netcdf(DATA / f"peluang_{nama_skenario}_{label}.nc")
    return tabel


def cetak_ringkasan(tabel, nama_skenario):
    print(f"\n=== Skenario {nama_skenario} ===")
    for label, nama_musim in sim.SEASONS.items():
        t = tabel[tabel["musim"] == label]
        ada = t["frac_darat"] > 0
        print(f"{nama_musim}: {len(t)} tanggal lepas")
        print(f"  tanggal lepas dengan partikel mendarat: {int(ada.sum())} dari {len(t)} ({ada.mean() * 100:.0f}%)")
        print(f"  rata-rata fraksi mendarat: {t['frac_darat'].mean() * 100:.1f}%, maksimum {t['frac_darat'].max() * 100:.1f}%")
        if ada.any():
            print(f"  waktu sampai pantai (tercepat per tanggal): median hari ke-{t.loc[ada, 'hari_tercepat'].median():.1f}, "
                  f"rentang {t.loc[ada, 'hari_tercepat'].min():.1f} sampai {t.loc[ada, 'hari_tercepat'].max():.1f}")
        print(f"  rata-rata fraksi keluar kotak data: {t['frac_keluar'].mean() * 100:.1f}%")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sensitivitas", action="store_true", help="jalankan juga variasi windage dan Kh")
    args = ap.parse_args()

    DATA.mkdir(exist_ok=True)
    daftar = SKENARIO if args.sensitivitas else {"dasar": SKENARIO["dasar"]}
    semua = []
    for nama, (w, kh) in daftar.items():
        print(f"\nSkenario {nama}: windage {w}, Kh {kh} m2/s")
        tabel = jalankan_skenario(nama, w, kh)
        cetak_ringkasan(tabel, nama)
        semua.append(tabel)
    gabung = pd.concat(semua, ignore_index=True)
    gabung.to_csv(DATA / "ringkasan_semua_skenario.csv", index=False)

    if args.sensitivitas:
        print("\n=== Perbandingan skenario (rata-rata fraksi mendarat | persen tanggal lepas yang ada pendaratan) ===")
        for label, nama_musim in sim.SEASONS.items():
            print(nama_musim)
            for nama in daftar:
                t = gabung[(gabung["skenario"] == nama) & (gabung["musim"] == label)]
                print(f"  {nama:9s} windage {daftar[nama][0]:.2f}, Kh {daftar[nama][1]:5.1f}: "
                      f"{t['frac_darat'].mean() * 100:5.1f}% | {(t['frac_darat'] > 0).mean() * 100:3.0f}%")


if __name__ == "__main__":
    main()
