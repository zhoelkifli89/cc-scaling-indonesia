// LANGKAH B: ekstraksi hujan per jam per zona, 2001-2024 (IMERG V07 dan GSMaP v8 MVK/GC).
// Tempel JSON zona dari langkah A (isi di antara "ZONAJSON:" dan ":AKHIR") ke ZONA di bawah.
// Versi yang dijalankan 16 Des 2026 sudah memuat 28 zona; zona tanpa data ditulis -999.
var CRS = 'EPSG:4326', TRANSFORM = [0.1, 0, -180, 0, -0.1, 90];
var FOLDER = 'CC_SCALING', TAHUN_AWAL = 2001, TAHUN_AKHIR = 2024, BLOK_TAHUN = 6;
var ZONA = ee.FeatureCollection(/* TEMPEL JSON ZONA DI SINI */);
var KODE = [100,101,102,103,104,105,106,107,108,109,110,111,112,113,200,201,202,203,204,205,206,207,208,209,210,211,212,213];

function keKamus(st, nama) {
  return ee.Dictionary(st.iterate(function (f, acc) {
    f = ee.Feature(f);
    var z = ee.Number(f.get('zona')).format('%d');
    return ee.List(nama).iterate(function (n, a) {
      var v = f.get(n);
      return ee.Dictionary(a).set(ee.String(n).cat('_').cat(z),
        ee.Algorithms.If(ee.Algorithms.IsEqual(v, null), -999, v));
    }, acc);
  }, ee.Dictionary({})));
}
function rataZona(img, nama) {
  var st = img.reduceRegions({collection: ZONA,
    reducer: nama.length === 1 ? ee.Reducer.mean().setOutputs(nama) : ee.Reducer.mean(), crs: CRS, crsTransform: TRANSFORM});
  return ee.Feature(null, keKamus(st, nama).set('waktu_utc',
    ee.Date(img.get('system:time_start')).format('YYYY-MM-dd HH:mm')));
}
function imergPerJam(t0, t1) {
  var col = ee.ImageCollection('NASA/GPM_L3/IMERG_V07').filterDate(t0, t1).select('precipitation');
  var awal = col.filter(ee.Filter.calendarRange(0, 0, 'minute'));
  var kedua = col.filter(ee.Filter.calendarRange(30, 30, 'minute')).map(function (im) {
    return im.set('t_pasangan', ee.Number(im.get('system:time_start')).subtract(1800000));
  });
  var gabung = ee.Join.saveFirst('pasangan').apply(awal, kedua,
    ee.Filter.equals({leftField: 'system:time_start', rightField: 't_pasangan'}));
  return ee.ImageCollection(gabung).map(function (im) {
    im = ee.Image(im);
    var p = ee.Image(ee.Algorithms.If(im.get('pasangan'), im.add(ee.Image(im.get('pasangan'))).divide(2), im));
    return p.updateMask(p.gte(0)).rename('imerg').copyProperties(im, ['system:time_start']);
  });
}
function gsmapPerJam(t0, t1) {
  return ee.ImageCollection('JAXA/GPM_L3/GSMaP/v8/operational').filterDate(t0, t1).map(function (im) {
    var p = im.select(['hourlyPrecipRate', 'hourlyPrecipRateGC'], ['mvk', 'gc']);
    return p.updateMask(p.gte(0)).copyProperties(im, ['system:time_start']);
  });
}
function kolom(nama) {
  var k = ['waktu_utc'];
  nama.forEach(function (n) { KODE.forEach(function (z) { k.push(n + '_' + z); }); });
  return k;
}
for (var y = TAHUN_AWAL; y <= TAHUN_AKHIR; y += BLOK_TAHUN) {
  var yA = Math.min(y + BLOK_TAHUN - 1, TAHUN_AKHIR);
  var t0 = ee.Date.fromYMD(y, 1, 1), t1 = ee.Date.fromYMD(yA + 1, 1, 1), tag = y + '_' + yA;
  Export.table.toDrive({collection: imergPerJam(t0, t1).map(function (im) { return rataZona(im, ['imerg']); }),
    description: 'imerg_' + tag, folder: FOLDER, fileFormat: 'CSV', selectors: kolom(['imerg'])});
  Export.table.toDrive({collection: gsmapPerJam(t0, t1).map(function (im) { return rataZona(im, ['mvk', 'gc']); }),
    description: 'gsmap_' + tag, folder: FOLDER, fileFormat: 'CSV', selectors: kolom(['mvk', 'gc'])});
}
