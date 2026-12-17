# Dew-point scaling of urban sub-daily rainfall extremes in Indonesian cities

Code for the article *Dew-point scaling of urban sub-daily rainfall extremes in Indonesian cities*
(Zulkifli Rais, Universitas Negeri Makassar). It estimates how extreme 1–24 h rainfall in 14 Indonesian
cities scales with pre-event dew point, using HadISD station dew point and three satellite rainfall
products (IMERG V07, GSMaP v8 MVK and gauge-adjusted GSMaP v8), 2001–2024.

## Contents

| Folder | What it does |
| --- | --- |
| `gee/langkahA_zona.js` | Google Earth Engine: urban and rural 0.1° cell zones per city (GHSL, MODIS land, SRTM) |
| `gee/langkahB_ekstrak.js` | Google Earth Engine: hourly zone-mean rainfall from IMERG and GSMaP (paste the zone JSON from step A) |
| `pipeline/konfigurasi.py` | Cities, stations, durations, quantiles, bootstrap sizes, seed |
| `pipeline/siapkan_data.py` | Reads HadISD files and the Earth Engine CSV exports; dew-point completeness (Table 1) |
| `pipeline/analisis.py` | Storm events, quantile-regression scaling, binning, segmented model, urban–rural contrast, covariate GPD and uplift factors, meta-regression, merging of products |
| `pipeline/inti.py`, `pipeline/fnm.py` | Core functions; Frisch–Newton quantile regression |
| `pipeline/sensitivitas_diurnal.py` | Scaling with time-of-day effects (single product) |
| `pipeline/kenaikan_atas_patah.py` | Uplift factors from events above the dew-point breakpoint |
| `pipeline/perpindahan_medan.py` | Effect of the 2013 relocation of the Medan station (Polonia to Kualanamu) |
| `pipeline/gambar_naskah.py` | Figures 1–6 of the article |
| `uji/` | Synthetic and Monte Carlo checks of the estimators (not research data) |

Comments and variable names are in Indonesian.

## Data (not included)

* HadISD v3.4.3.2025f station files (`*.nc.gz`) from the Met Office Hadley Centre, put in `masukan/hadisd/`.
  Licence: Non-Commercial Government Licence.
* Hourly zone rainfall exported from Google Earth Engine (`imerg_*.csv`, `gsmap_*.csv`), put in `masukan/gee/`.
* Coastlines for Figure 1: the `world-atlas` npm package (Natural Earth), converted to GeoJSON with `topojson-client`.

## Running

Python 3 with pandas, numpy, scipy, xarray, netCDF4, pyarrow, joblib and matplotlib.

```
cd pipeline
python siapkan_data.py --masukan ../masukan --antara ../antara --hasil ../hasil
python analisis.py --antara ../antara --hasil ../hasil/imerg --produk imerg
python analisis.py --antara ../antara --hasil ../hasil/gsmap --produk mvk,gc
python analisis.py --antara ../antara --hasil ../hasil/gabung --gabung ../hasil/imerg,../hasil/gsmap
python kenaikan_atas_patah.py ../antara ../hasil/imerg imerg
python kenaikan_atas_patah.py ../antara ../hasil/gsmap mvk_gc
python sensitivitas_diurnal.py ../antara ../hasil/imerg imerg
python perpindahan_medan.py ../antara ../hasil/gabung
python gambar_naskah.py ../antara ../hasil/gabung ../masukan/hadisd <geojson folder> ../hasil/gambar_naskah
```

The IMERG run takes about 30 minutes and the GSMaP run about an hour on a two-core machine.

## Licence

MIT (see `LICENSE`).
