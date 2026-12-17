// LANGKAH A: hitung zona urban/rural sekali, sebagai poligon sel 0,1 derajat (grid IMERG/GSMaP).
// Jalankan di Earth Engine Code Editor; Console mencetak "ZONAJSON:{...}:AKHIR".
// Salin JSON itu ke variabel ZONA pada langkahB_ekstrak.js.
var KOTA = [
  [0,'Jakarta',-6.18,106.83],[1,'Semarang',-6.97,110.42],[2,'Surabaya',-7.26,112.75],
  [3,'Denpasar',-8.65,115.22],[4,'Makassar',-5.14,119.42],[5,'Kupang',-10.17,123.61],
  [6,'Medan',3.59,98.67],[7,'Padang',-0.95,100.35],[8,'Pekanbaru',0.51,101.45],
  [9,'Palembang',-2.98,104.76],[10,'Pontianak',-0.03,109.33],[11,'Balikpapan',-1.27,116.83],
  [12,'Manado',1.47,124.84],[13,'Ambon',-3.70,128.18]];
var CRS = 'EPSG:4326', TRANSFORM = [0.1, 0, -180, 0, -0.1, 90];
var grid = ee.Projection(CRS, TRANSFORM);
// fraksi terbangun GHSL 2020 (100 m), fraksi daratan MODIS MOD44W (250 m), elevasi SRTM 90 m
var built = ee.Image('JRC/GHSL/P2023A/GHS_BUILT_S/2020').select('built_surface').divide(10000)
  .reduceResolution({reducer: ee.Reducer.mean(), maxPixels: 65535}).reproject(grid);
var land = ee.Image('MODIS/MOD44W/MOD44W_005_2000_02_24').select('water_mask').eq(0)
  .reduceResolution({reducer: ee.Reducer.mean(), maxPixels: 65535}).reproject(grid);
var elev = ee.Image('CGIAR/SRTM90_V4').select('elevation').unmask(0)
  .reduceResolution({reducer: ee.Reducer.mean(), maxPixels: 65535}).reproject(grid);
var fitur = ee.Image.cat(built.rename('built'), land.rename('land'), elev.rename('elev'));

var hasil = ee.FeatureCollection(KOTA.map(function (r) {
  var kode = r[0];
  var pt = ee.Geometry.Point([r[3], r[2]]);
  var wil = pt.buffer(100000).bounds();
  var jarak = ee.FeatureCollection([ee.Feature(pt)]).distance({searchRadius: 100000, maxError: 100}).reproject(grid);
  // urban: pusat piksel <= 10 km, terbangun >= 20 %, daratan >= 50 %; jika tak ada, semua piksel <= 10 km
  var urban1 = jarak.lte(10000).and(built.gte(0.20)).and(land.gte(0.5));
  var n1 = ee.Number(urban1.selfMask().reduceRegion({reducer: ee.Reducer.count(), geometry: wil, crs: CRS, crsTransform: TRANSFORM}).values().get(0));
  var urban = ee.Image(ee.Algorithms.If(n1.gt(0), urban1, jarak.lte(10000)));
  var eU = ee.Number(elev.updateMask(urban).reduceRegion({reducer: ee.Reducer.mean(), geometry: wil, crs: CRS, crsTransform: TRANSFORM}).values().get(0));
  // rural: 30-80 km, terbangun < 5 %, daratan >= 80 %, elevasi dalam +/-150 m dari urban
  var rural = jarak.gte(30000).and(jarak.lte(80000)).and(built.lt(0.05)).and(land.gte(0.8)).and(elev.subtract(eU).abs().lte(150));
  function poligon(mask, label, jenis) {
    var v = mask.selfMask().rename('m').reduceToVectors({geometry: wil, crs: CRS, crsTransform: TRANSFORM, geometryType: 'polygon', eightConnected: true, maxPixels: 1e9});
    var st = fitur.updateMask(mask).reduceRegion({reducer: ee.Reducer.mean().combine(ee.Reducer.count(), null, true), geometry: wil, crs: CRS, crsTransform: TRANSFORM});
    return ee.Feature(v.geometry(1), {zona: label, kode_kota: kode, kota: r[1], jenis: jenis, n_piksel: st.get('built_count'),
      built_mean: st.get('built_mean'), land_mean: st.get('land_mean'), elev_mean: st.get('elev_mean')});
  }
  return ee.FeatureCollection([poligon(urban, 100 + kode, 'urban'), poligon(rural, 200 + kode, 'rural')]);
})).flatten();
print('ringkas', hasil.map(function (f) { return f.setGeometry(null); }));
hasil.evaluate(function (fc, err) {
  print(err ? ('GALAT: ' + err) : ('ZONAJSON:' + JSON.stringify(fc) + ':AKHIR'));
});
