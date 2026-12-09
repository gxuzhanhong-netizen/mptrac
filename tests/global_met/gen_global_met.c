/*
  Generate synthetic global meteorological netCDF files for stress tests.

  The fields are analytic and smooth, so the files compress well and the
  resulting trajectories can be checked against the CPU reference.

  Usage:
    gen_global_met <base> <nx> <ny> <np> <nt> <dt_hours> <year> <mon> <day> <hour>
*/

#include <math.h>
#include <netcdf.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define ERR(e) do { \
    fprintf(stderr, "netCDF error: %s\n", nc_strerror(e)); \
    exit(EXIT_FAILURE); \
  } while (0)

static void check(int status) {
  if (status != NC_NOERR)
    ERR(status);
}

int main(int argc, char **argv) {

  if (argc != 11) {
    fprintf(stderr, "Usage: %s <base> <nx> <ny> <np> <nt> <dt_hours> "
	    "<year> <mon> <day> <hour>\n", argv[0]);
    return EXIT_FAILURE;
  }

  const char *base = argv[1];
  const int nx = atoi(argv[2]);
  const int ny = atoi(argv[3]);
  const int np = atoi(argv[4]);
  const int nt = atoi(argv[5]);
  const int dth = atoi(argv[6]);
  int year = atoi(argv[7]), mon = atoi(argv[8]);
  int day = atoi(argv[9]), hour = atoi(argv[10]);

  double *lon = malloc((size_t) nx * sizeof(double));
  double *lat = malloc((size_t) ny * sizeof(double));
  double *lev = malloc((size_t) np * sizeof(double));
  float *ps = malloc((size_t) nx * (size_t) ny * sizeof(float));
  float *zs = malloc((size_t) nx * (size_t) ny * sizeof(float));
  float *field = malloc((size_t) nx * (size_t) ny * (size_t) np
			* sizeof(float));

  if (!lon || !lat || !lev || !ps || !zs || !field) {
    fprintf(stderr, "Out of memory!\n");
    return EXIT_FAILURE;
  }

  /* Coordinates... */
  for (int i = 0; i < nx; i++)
    lon[i] = 360. * i / nx;
  for (int j = 0; j < ny; j++)
    lat[j] = -90. + 180. * j / (ny - 1);
  for (int k = 0; k < np; k++)
    lev[k] = 100000. * pow(0.001, (double) k / (np - 1));	/* Pa */

  /* Surface fields... */
  for (int j = 0; j < ny; j++)
    for (int i = 0; i < nx; i++) {
      const double la = lat[j] * M_PI / 180.;
      ps[j * nx + i] = (float) (100000. + 800. * cos(la));
      zs[j * nx + i] = 0.f;
    }

  for (int it = 0; it < nt; it++) {

    const double phase = 2. * M_PI * it / (nt > 1 ? nt : 1);

    int y = year, mo = mon, d = day, h = hour + it * dth;
    while (h >= 24) {
      h -= 24;
      d++;
    }

    char filename[1024];
    snprintf(filename, sizeof(filename), "%s_%04d_%02d_%02d_%02d.nc",
	     base, y, mo, d, h);

    int ncid, dim_lon, dim_lat, dim_lev, dim_time;
    int v_lon, v_lat, v_lev, v_time, v_u, v_v, v_w, v_t, v_ps, v_z;

    check(nc_create(filename, NC_CLOBBER | NC_NETCDF4, &ncid));
    check(nc_def_dim(ncid, "lon", (size_t) nx, &dim_lon));
    check(nc_def_dim(ncid, "lat", (size_t) ny, &dim_lat));
    check(nc_def_dim(ncid, "lev", (size_t) np, &dim_lev));
    check(nc_def_dim(ncid, "time", NC_UNLIMITED, &dim_time));

    check(nc_def_var(ncid, "lon", NC_DOUBLE, 1, &dim_lon, &v_lon));
    check(nc_def_var(ncid, "lat", NC_DOUBLE, 1, &dim_lat, &v_lat));
    check(nc_def_var(ncid, "lev", NC_DOUBLE, 1, &dim_lev, &v_lev));
    check(nc_def_var(ncid, "time", NC_DOUBLE, 1, &dim_time, &v_time));

    int dims3[4] = { dim_time, dim_lev, dim_lat, dim_lon };
    int dims2[3] = { dim_time, dim_lat, dim_lon };

    check(nc_def_var(ncid, "u", NC_FLOAT, 4, dims3, &v_u));
    check(nc_def_var(ncid, "v", NC_FLOAT, 4, dims3, &v_v));
    check(nc_def_var(ncid, "w", NC_FLOAT, 4, dims3, &v_w));
    check(nc_def_var(ncid, "t", NC_FLOAT, 4, dims3, &v_t));
    check(nc_def_var(ncid, "ps", NC_FLOAT, 3, dims2, &v_ps));
    check(nc_def_var(ncid, "z", NC_FLOAT, 3, dims2, &v_z));

    /* Compress the smooth test fields... */
    int vars[6] = { v_u, v_v, v_w, v_t, v_ps, v_z };
    for (int i = 0; i < 6; i++)
      check(nc_def_var_deflate(ncid, vars[i], 0, 1, 1));

    check(nc_enddef(ncid));

    check(nc_put_var_double(ncid, v_lon, lon));
    check(nc_put_var_double(ncid, v_lat, lat));
    check(nc_put_var_double(ncid, v_lev, lev));

    /* MPTRAC reads the time from the file name; store a matching stamp. */
    const double rtime = y * 10000. + mo * 100. + d + h / 24.;
    check(nc_put_var_double(ncid, v_time, &rtime));

    size_t start3[4] = { 0, 0, 0, 0 };
    size_t count3[4] = { 1, (size_t) np, (size_t) ny, (size_t) nx };

    /* Temperature [K]... */
    for (int k = 0; k < np; k++) {
      const double p = lev[k] / 100000.;
      for (int j = 0; j < ny; j++) {
	const double la = lat[j] * M_PI / 180.;
	const double t0 = 210. + 45. * pow(p, 0.22)
	  + 12. * cos(la) * cos(la) * cos(phase);
	for (int i = 0; i < nx; i++)
	  field[((size_t) k * ny + j) * nx + i] = (float) t0;
      }
    }
    check(nc_put_vara_float(ncid, v_t, start3, count3, field));

    /* Zonal wind [m/s]... */
    for (int k = 0; k < np; k++) {
      const double p = lev[k] / 100000.;
      const double jet = exp(-pow((p - 0.25) / 0.25, 2));
      for (int j = 0; j < ny; j++) {
	const double la = lat[j] * M_PI / 180.;
	const double u0 = 8. + 28. * jet * sin(2. * la) * sin(2. * la);
	for (int i = 0; i < nx; i++) {
	  const double lo = lon[i] * M_PI / 180.;
	  field[((size_t) k * ny + j) * nx + i] =
	    (float) (u0 + 4. * cos(lo + phase) * cos(la));
	}
      }
    }
    check(nc_put_vara_float(ncid, v_u, start3, count3, field));

    /* Meridional wind [m/s]... */
    for (int k = 0; k < np; k++) {
      const double p = lev[k] / 100000.;
      for (int j = 0; j < ny; j++) {
	const double la = lat[j] * M_PI / 180.;
	for (int i = 0; i < nx; i++) {
	  const double lo = lon[i] * M_PI / 180.;
	  field[((size_t) k * ny + j) * nx + i] =
	    (float) (6. * sin(2. * lo + phase) * cos(la)
		     * exp(-pow((p - 0.5) / 0.4, 2)));
	}
      }
    }
    check(nc_put_vara_float(ncid, v_v, start3, count3, field));

    /* Vertical velocity [Pa/s]... */
    for (int k = 0; k < np; k++) {
      const double p = lev[k] / 100000.;
      for (int j = 0; j < ny; j++) {
	const double la = lat[j] * M_PI / 180.;
	for (int i = 0; i < nx; i++) {
	  const double lo = lon[i] * M_PI / 180.;
	  field[((size_t) k * ny + j) * nx + i] =
	    (float) (0.02 * sin(2. * lo + phase) * cos(la)
		     * exp(-pow((p - 0.6) / 0.3, 2)));
	}
      }
    }
    check(nc_put_vara_float(ncid, v_w, start3, count3, field));

    size_t start2[3] = { 0, 0, 0 };
    size_t count2[3] = { 1, (size_t) ny, (size_t) nx };
    check(nc_put_vara_float(ncid, v_ps, start2, count2, ps));
    check(nc_put_vara_float(ncid, v_z, start2, count2, zs));

    check(nc_close(ncid));

    printf("%s: %d x %d x %d\n", filename, nx, ny, np);
  }

  free(lon);
  free(lat);
  free(lev);
  free(ps);
  free(zs);
  free(field);

  return EXIT_SUCCESS;
}
