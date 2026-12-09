/*
  subgrid.c - extract a longitude/latitude subgrid from a global meteo file.

  The sliding-window option (MET_WINDOW=1) lets MPTRAC read a spatial window
  of a global grid.  To prove that reading a window gives exactly the same
  numbers as reading a standalone file that contains only that region, this
  tool writes such a standalone file.

  Usage:
    subgrid <src.nc> <dst.nc> <lon0> <nlon> <lat0> <nlat> [wrap]

  lon0/nlon and lat0/nlat are indices into the global grid.  If the longitude
  range runs past the last column it continues at the first one (index wrap),
  which is what a window across the date line does.  Longitudes of the output
  file are normalised to (-180, 180].

  The output holds the variables u, v, w, t (time, lev, lat, lon) and
  ps, z (time, lat, lon), which is exactly what gen_global_met.c writes.

  Example:
    subgrid met025/ifs_2011_06_05_06.nc region.nc 1320 400 421 300
*/

#include <libgen.h>
#include <math.h>
#include <netcdf.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define NC_CHECK(call) do {                                            \
    const int _s = (call);                                             \
    if (_s != NC_NOERR) {                                              \
      fprintf(stderr, "subgrid: %s -> %s\n", #call, nc_strerror(_s));  \
      exit(EXIT_FAILURE);                                              \
    }                                                                  \
  } while (0)

static const char *const VAR3D[] = { "u", "v", "w", "t" };
static const char *const VAR2D[] = { "ps", "z" };
#define NVAR3D ((int) (sizeof(VAR3D) / sizeof(VAR3D[0])))
#define NVAR2D ((int) (sizeof(VAR2D) / sizeof(VAR2D[0])))

int main(int argc, char *argv[]) {

  if (argc != 7) {
    fprintf(stderr,
	    "usage: %s <src.nc> <dst.nc> <lon0> <nlon> <lat0> <nlat>\n",
	    argv[0]);
    return EXIT_FAILURE;
  }

  const char *srcfile = argv[1];
  const char *dstfile = argv[2];
  const int i0 = atoi(argv[3]);
  const int n = atoi(argv[4]);
  const int j0 = atoi(argv[5]);
  const int m = atoi(argv[6]);

  int ncid_s, ncid_d;

  /* Open source... */
  NC_CHECK(nc_open(srcfile, NC_NOWRITE, &ncid_s));

  int dim_lon_s, dim_lat_s, dim_lev_s, dim_time_s;
  NC_CHECK(nc_inq_dimid(ncid_s, "lon", &dim_lon_s));
  NC_CHECK(nc_inq_dimid(ncid_s, "lat", &dim_lat_s));
  NC_CHECK(nc_inq_dimid(ncid_s, "lev", &dim_lev_s));
  NC_CHECK(nc_inq_dimid(ncid_s, "time", &dim_time_s));

  size_t nxg, nyg, nlev, ntime;
  NC_CHECK(nc_inq_dimlen(ncid_s, dim_lon_s, &nxg));
  NC_CHECK(nc_inq_dimlen(ncid_s, dim_lat_s, &nyg));
  NC_CHECK(nc_inq_dimlen(ncid_s, dim_lev_s, &nlev));
  NC_CHECK(nc_inq_dimlen(ncid_s, dim_time_s, &ntime));

  /* Longitude may wrap around the date line, latitude may not. */
  if (i0 < 0 || n < 2 || i0 >= (int) nxg || n > (int) nxg
      || j0 < 0 || m < 2 || j0 + m > (int) nyg) {
    fprintf(stderr, "subgrid: index range out of bounds (%zu x %zu)\n",
	    nxg, nyg);
    return EXIT_FAILURE;
  }

  printf("subgrid: %s (%zu x %zu x %zu x %zu) -> %d x %d at (%d, %d)\n",
	 srcfile, ntime, nlev, nyg, nxg, n, m, i0, j0);

  /* Read coordinates... */
  double *lon = malloc(sizeof(double) * nxg);
  double *lat = malloc(sizeof(double) * nyg);
  double *lev = malloc(sizeof(double) * nlev);
  if (!lon || !lat || !lev) {
    fprintf(stderr, "subgrid: out of memory\n");
    return EXIT_FAILURE;
  }

  int varid;
  NC_CHECK(nc_inq_varid(ncid_s, "lon", &varid));
  NC_CHECK(nc_get_var_double(ncid_s, varid, lon));
  NC_CHECK(nc_inq_varid(ncid_s, "lat", &varid));
  NC_CHECK(nc_get_var_double(ncid_s, varid, lat));
  NC_CHECK(nc_inq_varid(ncid_s, "lev", &varid));
  NC_CHECK(nc_get_var_double(ncid_s, varid, lev));

  /* Create destination... */
  NC_CHECK(nc_create(dstfile, NC_NETCDF4 | NC_CLOBBER, &ncid_d));

  int d_lon, d_lat, d_lev, d_time;
  NC_CHECK(nc_def_dim(ncid_d, "lon", (size_t) n, &d_lon));
  NC_CHECK(nc_def_dim(ncid_d, "lat", (size_t) m, &d_lat));
  NC_CHECK(nc_def_dim(ncid_d, "lev", nlev, &d_lev));
  NC_CHECK(nc_def_dim(ncid_d, "time", ntime, &d_time));

  int v_lon, v_lat, v_lev;
  NC_CHECK(nc_def_var(ncid_d, "lon", NC_DOUBLE, 1, &d_lon, &v_lon));
  NC_CHECK(nc_def_var(ncid_d, "lat", NC_DOUBLE, 1, &d_lat, &v_lat));
  NC_CHECK(nc_def_var(ncid_d, "lev", NC_DOUBLE, 1, &d_lev, &v_lev));

  int dims3[4] = { d_time, d_lev, d_lat, d_lon };
  int dims2[3] = { d_time, d_lat, d_lon };
  int v3[NVAR3D], v2[NVAR2D];

  for (int i = 0; i < NVAR3D; i++) {
    NC_CHECK(nc_def_var(ncid_d, VAR3D[i], NC_FLOAT, 4, dims3, &v3[i]));
    NC_CHECK(nc_def_var_deflate(ncid_d, v3[i], 1, 1, 1));
  }
  for (int i = 0; i < NVAR2D; i++) {
    NC_CHECK(nc_def_var(ncid_d, VAR2D[i], NC_FLOAT, 3, dims2, &v2[i]));
    NC_CHECK(nc_def_var_deflate(ncid_d, v2[i], 1, 1, 1));
  }

  NC_CHECK(nc_enddef(ncid_d));

  /* Write coordinates, normalising longitudes to (-180, 180]... */
  {
    double *l = malloc(sizeof(double) * (size_t) n);
    if (!l) {
      fprintf(stderr, "subgrid: out of memory\n");
      return EXIT_FAILURE;
    }
    for (int i = 0; i < n; i++) {
      const int idx = (i0 + i) % (int) nxg;
      l[i] = lon[idx];
      while (l[i] > 180.)
	l[i] -= 360.;
      while (l[i] <= -180.)
	l[i] += 360.;
    }
    NC_CHECK(nc_put_var_double(ncid_d, v_lon, l));
    free(l);
  }
  NC_CHECK(nc_put_var_double(ncid_d, v_lat, &lat[j0]));
  NC_CHECK(nc_put_var_double(ncid_d, v_lev, lev));

  /* Copy the 3-D variables, split into the part before and after the
     wrap-around of the longitude index... */
  const int n1 = (i0 + n <= (int) nxg) ? n : (int) nxg - i0;
  const int n2 = n - n1;

  for (int iv = 0; iv < NVAR3D; iv++) {

    int vs;
    NC_CHECK(nc_inq_varid(ncid_s, VAR3D[iv], &vs));

    float *buf = malloc(sizeof(float) * (size_t) n * (size_t) m
			* (size_t) nlev);
    if (!buf) {
      fprintf(stderr, "subgrid: out of memory\n");
      return EXIT_FAILURE;
    }

    for (size_t it = 0; it < ntime; it++) {

      size_t start[4] = { it, 0, (size_t) j0, (size_t) i0 };
      size_t count[4] = { 1, nlev, (size_t) m, (size_t) n1 };

      if (n1 == n) {
	NC_CHECK(nc_get_vara_float(ncid_s, vs, start, count, buf));
      } else {
	/* The rows read from the file are narrower than the rows of the
	   output, so they have to be copied row by row. */
	float *tmp = malloc(sizeof(float) * (size_t) n1 * (size_t) m
			    * (size_t) nlev);
	if (!tmp) {
	  fprintf(stderr, "subgrid: out of memory\n");
	  return EXIT_FAILURE;
	}
	NC_CHECK(nc_get_vara_float(ncid_s, vs, start, count, tmp));
	for (size_t ip = 0; ip < nlev; ip++)
	  for (int iy = 0; iy < m; iy++)
	    memcpy(&buf[((ip * (size_t) m) + (size_t) iy) * (size_t) n],
		   &tmp[((ip * (size_t) m) + (size_t) iy) * (size_t) n1],
		   sizeof(float) * (size_t) n1);
	free(tmp);
      }

      if (n2 > 0) {
	start[3] = 0;
	count[3] = (size_t) n2;
	float *tmp = malloc(sizeof(float) * (size_t) n2 * (size_t) m
			    * (size_t) nlev);
	if (!tmp) {
	  fprintf(stderr, "subgrid: out of memory\n");
	  return EXIT_FAILURE;
	}
	NC_CHECK(nc_get_vara_float(ncid_s, vs, start, count, tmp));
	for (size_t ip = 0; ip < nlev; ip++)
	  for (int iy = 0; iy < m; iy++)
	    memcpy(&buf[((ip * (size_t) m) + (size_t) iy) * (size_t) n
			+ (size_t) n1],
		   &tmp[((ip * (size_t) m) + (size_t) iy) * (size_t) n2],
		   sizeof(float) * (size_t) n2);
	free(tmp);
      }

      size_t dstart[4] = { it, 0, 0, 0 };
      size_t dcount[4] = { 1, nlev, (size_t) m, (size_t) n };
      NC_CHECK(nc_put_vara_float(ncid_d, v3[iv], dstart, dcount, buf));
    }

    free(buf);
  }

  for (int iv = 0; iv < NVAR2D; iv++) {

    int vs;
    NC_CHECK(nc_inq_varid(ncid_s, VAR2D[iv], &vs));

    float *buf = malloc(sizeof(float) * (size_t) n * (size_t) m);
    if (!buf) {
      fprintf(stderr, "subgrid: out of memory\n");
      return EXIT_FAILURE;
    }

    for (size_t it = 0; it < ntime; it++) {

      size_t start[3] = { it, (size_t) j0, (size_t) i0 };
      size_t count[3] = { 1, (size_t) m, (size_t) n1 };

      if (n1 == n) {
	NC_CHECK(nc_get_vara_float(ncid_s, vs, start, count, buf));
      } else {
	float *tmp = malloc(sizeof(float) * (size_t) n1 * (size_t) m);
	if (!tmp) {
	  fprintf(stderr, "subgrid: out of memory\n");
	  return EXIT_FAILURE;
	}
	NC_CHECK(nc_get_vara_float(ncid_s, vs, start, count, tmp));
	for (int iy = 0; iy < m; iy++)
	  memcpy(&buf[(size_t) iy * (size_t) n],
		 &tmp[(size_t) iy * (size_t) n1],
		 sizeof(float) * (size_t) n1);
	free(tmp);
      }

      if (n2 > 0) {
	start[2] = 0;
	count[2] = (size_t) n2;
	float *tmp = malloc(sizeof(float) * (size_t) n2 * (size_t) m);
	if (!tmp) {
	  fprintf(stderr, "subgrid: out of memory\n");
	  return EXIT_FAILURE;
	}
	NC_CHECK(nc_get_vara_float(ncid_s, vs, start, count, tmp));
	for (int iy = 0; iy < m; iy++)
	  memcpy(&buf[(size_t) iy * (size_t) n + (size_t) n1],
		 &tmp[(size_t) iy * (size_t) n2],
		 sizeof(float) * (size_t) n2);
	free(tmp);
      }

      size_t dstart[3] = { it, 0, 0 };
      size_t dcount[3] = { 1, (size_t) m, (size_t) n };
      NC_CHECK(nc_put_vara_float(ncid_d, v2[iv], dstart, dcount, buf));
    }

    free(buf);
  }

  NC_CHECK(nc_close(ncid_d));
  NC_CHECK(nc_close(ncid_s));

  free(lon);
  free(lat);
  free(lev);

  return EXIT_SUCCESS;
}
