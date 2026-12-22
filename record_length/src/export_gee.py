"""Longer record for the EVI paper: MODIS monthly EVI (1 km), Feb 2000 - Nov 2026,
for the 4 governorates and for 0.25-degree grid cells inside the Kurdistan Region, plus the Sentinel-2
governorate EVI for Jan 2025 - Nov 2026 (same mask, formula and scale as the study).
Climate: ERA5-Land temperature + precipitation and CHIRPS precipitation, because TerraClimate stops in
December 2024 on Earth Engine; TerraClimate is also saved up to 2024 so the two sources can be compared.
Writes 4 CSVs to OUT_DIR. Does not change any existing file."""
import os, time
import numpy as np, pandas as pd, geopandas as gpd
from shapely.geometry import box

BASE_DIR = "."                                 # folder that holds the inputs and outputs
SHP_DIR = os.path.join(BASE_DIR, "shapefiles")
OUT_DIR = os.path.join(BASE_DIR, "record_length", "data")
GEE_PROJECT = "your-gee-project-id"
FILES = {'Erbil': 'Erbil_Province.shp', 'Duhok': 'Duhok_Province.shp',
         'Sulaymaniyah': 'Sulaimaniyah_Province.shp', 'Halabja': 'Halabja_Province.shp'}
Y0, Y1, END, CELL = 2000, 2026, "2026-12-01", 0.25     # END is exclusive: last month = November 2026


def make_units(gov):
    """Governorates + grid cells with at least half their area inside the region."""
    region = gov.geometry.union_all() if hasattr(gov.geometry, 'union_all') else gov.geometry.unary_union
    x0, y0, x1, y1 = region.bounds
    rows = [dict(unit=n, kind='governorate', governorate=n, geometry=g) for n, g in zip(gov.unit, gov.geometry)]
    for x in np.arange(np.floor(x0 / CELL) * CELL, x1, CELL):
        for y in np.arange(np.floor(y0 / CELL) * CELL, y1, CELL):
            c = box(x, y, x + CELL, y + CELL); part = c.intersection(region)
            if part.area >= 0.5 * c.area:
                owner = max(zip(gov.unit, gov.geometry), key=lambda t: t[1].intersection(c).area)[0]
                rows.append(dict(unit=f"c{x + CELL/2:.3f}_{y + CELL/2:.3f}", kind='cell', governorate=owner, geometry=part))
    return gpd.GeoDataFrame(rows, crs=4326)


def main():
    import ee
    try:
        ee.Initialize(project=GEE_PROJECT)
    except Exception:
        ee.Authenticate(); ee.Initialize(project=GEE_PROJECT)
    os.makedirs(OUT_DIR, exist_ok=True)
    gov = gpd.GeoDataFrame([dict(unit=k, geometry=gpd.read_file(os.path.join(SHP_DIR, f)).to_crs(4326).dissolve().geometry.iloc[0])
                            for k, f in FILES.items()], crs=4326)
    units = make_units(gov)
    units.drop(columns='geometry').assign(lon=units.representative_point().x, lat=units.representative_point().y)\
         .to_csv(os.path.join(OUT_DIR, 'units.csv'), index=False)
    print(len(units) - 4, 'grid cells + 4 governorates')
    fc = ee.FeatureCollection([ee.Feature(ee.Geometry(g.simplify(0.002).__geo_interface__), {'unit': u})
                               for u, g in zip(units.unit, units.geometry)])

    def evi_img(i):
        good = i.select('DetailedQA').bitwiseAnd(3).lte(1)      # MODLAND QA: good or marginal
        return i.select('EVI').updateMask(good).multiply(0.0001).copyProperties(i, ['system:time_start'])

    def tc_img(i):
        t = i.select('tmmx').add(i.select('tmmn')).multiply(0.05).rename('tc_temp_c')
        return i.select('pr').rename('tc_precip_mm').addBands(t).copyProperties(i, ['system:time_start'])

    def era_img(i):
        p = i.select('total_precipitation_sum').multiply(1000).rename('era_precip_mm')
        return p.addBands(i.select('temperature_2m').subtract(273.15).rename('era_temp_c')).copyProperties(i, ['system:time_start'])

    def get(obj, tries=4):
        for k in range(tries):
            try:
                return obj.getInfo()
            except Exception as e:
                if k == tries - 1:
                    raise
                print('  retrying after:', str(e)[:80]); time.sleep(10 * (k + 1))

    def table(col, reducer, scale, cols, year):
        def per_image(i):
            d = ee.Date(i.get('system:time_start')).format('YYYY-MM-01')
            return i.reduceRegions(fc, reducer, scale).map(lambda f: ee.Feature(None, f.toDictionary()).set('date', d))
        out = ee.FeatureCollection(col.filterDate(f'{year}-01-01', min(f'{year + 1}-01-01', END)).map(per_image)).flatten()
        return [{k: f['properties'].get(k) for k in cols + ['unit', 'date']} for f in get(out)['features']]

    def chirps(year):
        months = ee.List.sequence(1, 11 if year == Y1 else 12)
        day = ee.ImageCollection('UCSB-CHG/CHIRPS/DAILY')
        def m(k):
            a = ee.Date.fromYMD(year, k, 1)
            return day.filterDate(a, a.advance(1, 'month')).sum().rename('chirps_mm').addBands(
                ee.Image(0).rename('zero')).set('system:time_start', a.millis())
        return ee.ImageCollection.fromImages(months.map(m))

    evi = ee.ImageCollection('MODIS/061/MOD13A3').select(['EVI', 'DetailedQA']).map(evi_img)
    era = ee.ImageCollection('ECMWF/ERA5_LAND/MONTHLY_AGGR').map(era_img)
    tcl = ee.ImageCollection('IDAHO_EPSCOR/TERRACLIMATE').map(tc_img)
    er = ee.Reducer.median().combine(ee.Reducer.count(), sharedInputs=True)
    mean = ee.Reducer.mean()
    E, C, H, T = [], [], [], []
    for y in range(Y0, Y1 + 1):
        E += table(evi, er, 1000, ['median', 'count'], y)
        C += table(era, mean, 5000, ['era_precip_mm', 'era_temp_c'], y)
        H += table(chirps(y), mean, 5000, ['chirps_mm'], y)
        if y <= 2024:
            T += table(tcl, mean, 4000, ['tc_precip_mm', 'tc_temp_c'], y)
        print(y, len(E), 'EVI rows,', len(C), 'climate rows')
    E = pd.DataFrame(E).rename(columns={'median': 'evi_median', 'count': 'valid_pixels'})
    d = pd.DataFrame(C)
    for t in (pd.DataFrame(H), pd.DataFrame(T), E):
        d = d.merge(t, on=['unit', 'date'], how='left')
    d = d.sort_values(['unit', 'date'])
    d.to_csv(os.path.join(OUT_DIR, 'modis_evi_climate_2000_2026.csv'), index=False)

    # Sentinel-2 governorate EVI for the new months, same method as get_monthly_data_for_region() in the study notebook
    def s2_img(i):
        scl = i.select('SCL'); b = i.updateMask(scl.eq(4).Or(scl.eq(5))).divide(10000)
        e = b.expression('2.5*((N-R)/(N+6.0*R-7.5*B+1.0))', {'N': b.select('B8'), 'R': b.select('B4'), 'B': b.select('B2')}).rename('EVI')
        return e.updateMask(e.gt(-0.2).And(e.lt(0.9))).copyProperties(i, ['system:time_start'])
    red = ee.Reducer.mean().combine(ee.Reducer.median(), sharedInputs=True).combine(ee.Reducer.count(), sharedInputs=True)
    rows = []
    for name in FILES:
        roi = ee.Geometry(gov.set_index('unit').geometry[name].__geo_interface__).simplify(0.001)
        for m0 in pd.date_range('2025-01-01', '2026-11-01', freq='MS'):
            m1 = m0 + pd.DateOffset(months=1)
            col = (ee.ImageCollection('COPERNICUS/S2_SR_HARMONIZED').filterBounds(roi).filterDate(f'{m0:%Y-%m-%d}', f'{m1:%Y-%m-%d}')
                   .filter(ee.Filter.lt('CLOUDY_PIXEL_PERCENTAGE', 80)).map(s2_img))
            v = get(col.median().reduceRegion(reducer=red, geometry=roi, scale=100, maxPixels=1e10, bestEffort=True)) if get(col.size()) else {}
            rows.append(dict(region=name, date=f'{m0:%Y-%m-%d}', evi_mean=v.get('EVI_mean'), evi_median=v.get('EVI_median'), valid_pixels=v.get('EVI_count')))
        print('Sentinel-2 2025-2026:', name)
        pd.DataFrame(rows).to_csv(os.path.join(OUT_DIR, 's2_evi_2025_2026.csv'), index=False)

    s2 = pd.read_csv(os.path.join(BASE_DIR, 'data', 'evi_climate_kurdistan_2016_2024.csv'))
    s2['date'] = pd.to_datetime(s2['date'], format='mixed').dt.strftime('%Y-%m-01')
    m = s2.merge(d, left_on=['region', 'date'], right_on=['unit', 'date'], suffixes=('_s2', '_modis'))
    m[['region', 'date', 'evi_median_s2', 'evi_median_modis']].to_csv(os.path.join(OUT_DIR, 's2_vs_modis_overlap.csv'), index=False)
    print('Sentinel-2 vs MODIS correlation:\n', m.groupby('region')[['evi_median_s2', 'evi_median_modis']].corr().iloc[0::2, 1])
    print('Finished. Files are in', OUT_DIR)


if __name__ == '__main__':
    main()
