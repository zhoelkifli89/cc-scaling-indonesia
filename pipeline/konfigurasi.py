"""Konfigurasi bersama untuk pipeline CC scaling hujan ekstrem kota Indonesia."""

# kode, kota, rezim, lat, lon, kandidat WMO (berurutan: utama, cadangan)
KOTA = [
    (0, "Jakarta", "monsoonal", -6.18, 106.83, ["96749", "96741"]),  # Kemayoran 96743 berakhir 1987
    (1, "Semarang", "monsoonal", -6.97, 110.42, ["96839"]),
    (2, "Surabaya", "monsoonal", -7.26, 112.75, ["96935"]),
    (3, "Denpasar", "monsoonal", -8.65, 115.22, ["97230"]),
    (4, "Makassar", "monsoonal", -5.14, 119.42, ["97180"]),
    (5, "Kupang", "monsoonal", -10.17, 123.61, ["97372"]),
    (6, "Medan", "equatorial", 3.59, 98.67, ["96035"]),
    (7, "Padang", "equatorial", -0.95, 100.35, ["96163"]),  # Tabing, berakhir Juni 2021
    (8, "Pekanbaru", "equatorial", 0.51, 101.45, ["96109"]),
    (9, "Palembang", "equatorial", -2.98, 104.76, ["96221"]),
    (10, "Pontianak", "equatorial", -0.03, 109.33, ["96581"]),
    (11, "Balikpapan", "equatorial", -1.27, 116.83, ["96633"]),
    (12, "Manado", "local", 1.47, 124.84, ["97014"]),
    (13, "Ambon", "local", -3.70, 128.18, ["97724"]),
]

TAHUN_AWAL, TAHUN_AKHIR = 2001, 2024
PRODUK = ["imerg", "mvk", "gc"]          # IMERG V07, GSMaP v8 MVK, GSMaP v8 gauge-adjusted
NAMA_PRODUK = {"imerg": "IMERG V07", "mvk": "GSMaP MVK", "gc": "GSMaP GC"}
JENIS = {"urban": 100, "rural": 200}
DURASI = [1, 3, 6, 12, 24]               # jam
TAU = [0.90, 0.95, 0.99]

AMBANG_BASAH = 0.1      # mm/jam
JEDA_BADAI = 6          # jam kering pemisah badai (runs declustering)
JENDELA_TD = (12, 1)    # rata-rata Td dari t0-12 jam s.d. t0-1 jam
MIN_OBS_TD = 2
MIN_LENGKAP_TD = 0.80   # proporsi hari dengan >= 4 laporan Td
KUANTIL_AMBANG_GPD = 0.90
KALA_ULANG = [2, 5, 10]
DELTA_TD = [1.0, 2.0]
ALPHA_MDPDE = [0.1, 0.2, 0.5]

B_BOOT = 300            # replikasi bootstrap blok-tahun untuk laju scaling
B_BOOT_GPD = 200        # replikasi bootstrap untuk GPD dan faktor kenaikan
SEED = 20261216
