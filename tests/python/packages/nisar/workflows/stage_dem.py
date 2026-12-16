import os
import subprocess
import argparse
from glob import glob
from tempfile import TemporaryDirectory

import numpy.testing as npt
import pytest
from nisar.workflows import stage_dem
from osgeo import gdal

from shapely import wkt

import iscetest


def test_dateline_crossing():
    # Polygon on Ross Ice Shelf (Antarctica)
    # crossing the dateline
    polygon_wkt = 'POLYGON((-160.9795 -76.9215,163.3981 -77.0962,' \
                  '          152.885 -81.8908,-149.3722 -81.6129,-160.9795 -76.9215))'
    polygon = wkt.loads(polygon_wkt)

    # Check if crossing dateline
    polys = stage_dem.check_dateline(polygon)

    assert (len(polys) == 2)


def test_unwrap_antimeridian():
    # RSLC perimeters at two heights crossing the antimeridian (Southern
    # Ocean), as get_geo_perimeter_wkt returns them: in [-180, 180]
    poly_min = wkt.loads('POLYGON((179.0 -64.9,-173.1 -64.8,'
                         '-173.9 -61.7,179.4 -61.8,179.0 -64.9))')
    poly_max = wkt.loads('POLYGON((179.1 -64.95,-173.0 -64.85,'
                         '-173.8 -61.75,179.5 -61.85,179.1 -64.95))')
    # Wrapped, they span almost the whole globe
    assert poly_min.bounds[2] - poly_min.bounds[0] > 180

    poly_min, poly_max = stage_dem.unwrap_antimeridian([poly_min, poly_max])
    poly = poly_min | poly_max
    assert poly.is_valid
    npt.assert_allclose(poly.bounds, (179.0, -64.95, 187.0, -61.7))

    # The union is split at the antimeridian again
    polys = stage_dem.check_dateline(poly)
    assert len(polys) == 2
    assert all(p.is_valid for p in polys)

    # Polygons that don't cross the antimeridian stay as they are
    poly = wkt.loads('POLYGON((10 0,11 0,11 1,10 1,10 0))')
    assert stage_dem.unwrap_antimeridian([poly])[0].equals(poly)


def test_point2epsg():
    # Coordinate points taken from track-frame database

    npt.assert_equal(stage_dem.point2epsg(-162.377, 0.881), 32603)
    npt.assert_equal(stage_dem.point2epsg(-108.511, 8.901), 32612)
    npt.assert_equal(stage_dem.point2epsg(151.555, -34.963), 32756)
    npt.assert_equal(stage_dem.point2epsg(81.863, 0.817), 32644)
    npt.assert_equal(stage_dem.point2epsg(-21.748, 80.49), 3413)
    npt.assert_equal(stage_dem.point2epsg(77.191, -79.856), 3031)


def test_run_stage_dem():
    # Argparse
    opts = argparse.Namespace(
        product=os.path.join(iscetest.data, "Greenland.h5"),
        outfile='dem.vrt', bbox=None, filepath='file',
        margin=1, version='1.1')

    try:
        stage_dem.main(opts)
    except subprocess.CalledProcessError:
        print('S3 bucket not accessible')


def test_check_overlap():
    # Determine poliygon covered by RSLC
    rslc_file = os.path.join(iscetest.data, 'Greenland.h5')

    poly = stage_dem.determine_polygon(rslc_file, None)
    polys = stage_dem.check_dateline(poly)

    # Determine overlap
    overlap = stage_dem.check_dem_overlap('dem.vrt', polys)

    npt.assert_allclose(overlap, 100, rtol=1e-3)


@pytest.mark.parametrize("version", ["1.0", "1.1", "1.2"])
def test_dem_description(version: str):
    with TemporaryDirectory() as tmpdir:
        product = os.path.join(iscetest.data, "Greenland.h5")
        outfile = os.path.join(tmpdir, "dem.vrt")
        opts = argparse.Namespace(
            product=product,
            outfile=outfile,
            bbox=None,
            filepath="file",
            margin=1,
            version=version,
        )
        stage_dem.main(opts)

        ds = gdal.Open(outfile, gdal.GA_ReadOnly)
        vrt_descr = ds.GetMetadataItem("dem_description")
        assert len(vrt_descr) > 0

        tiff_files = glob(os.path.join(tmpdir, "dem_*.tiff"))
        assert len(tiff_files) > 0

        for tiff_file in tiff_files:
            ds = gdal.Open(tiff_file, gdal.GA_ReadOnly)
            tiff_descr = ds.GetMetadataItem("dem_description")
            assert tiff_descr == vrt_descr


if __name__ == "__main__":
    test_dateline_crossing()
    test_point2epsg()
    test_run_stage_dem()
    test_check_overlap()
