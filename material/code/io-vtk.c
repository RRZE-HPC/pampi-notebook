#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <mpi.h>

int main(int argc, char *argv[]) {
    int rank, size;
    MPI_Init(&argc, &argv);
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);

    const char *filename = "data/io-fields.vtk";

    // the global grid of points; x (index i) is the fastest dimension in the file
    const int imax = 32, jmax = 24, kmax = 16;
    const double h = 0.1;
    const int N = imax * jmax * kmax;

    // 3D process grid; dimension 0 runs along k, 1 along j, 2 along i
    int dims[3] = { 0, 0, 0 }, periods[3] = { 0, 0, 0 }, coords[3];
    MPI_Dims_create(size, 3, dims);
    MPI_Comm comm;
    MPI_Cart_create(MPI_COMM_WORLD, 3, dims, periods, 0, &comm);
    MPI_Comm_rank(comm, &rank);
    MPI_Cart_coords(comm, rank, 3, coords);

    // size and offset of the local block, computed from the coordinates
    #define SIZE_OF(c, n, p)  ((n) / (p) + ((c) < (n) % (p) ? 1 : 0))
    #define START_OF(c, n, p) ((c) * ((n) / (p)) + ((c) < (n) % (p) ? (c) : (n) % (p)))
    const int gsize[3] = { kmax, jmax, imax };
    int lsize[3], offset[3];
    for (int d = 0; d < 3; ++d) {
        lsize[d]  = SIZE_OF(coords[d], gsize[d], dims[d]);
        offset[d] = START_OF(coords[d], gsize[d], dims[d]);
    }
    const int kl = lsize[0], jl = lsize[1], il = lsize[2], cnt = kl * jl * il;

    // the local pressure with one layer of ghost cells, as in a solver
    #define IDX(i, j, k) (((size_t)(k) * (jl + 2) + (j)) * (il + 2) + (i))
    double *p = calloc((size_t)(il + 2) * (jl + 2) * (kl + 2), sizeof(double));

    // the text parts of the file - identical on all processes
    char header[256], shead[64], vhead[64];
    const int hlen = snprintf(header, sizeof(header),
                              "# vtk DataFile Version 3.0\nPAMPI MPI-IO example\nBINARY\nDATASET STRUCTURED_POINTS\n"
                              "DIMENSIONS %d %d %d\nORIGIN 0 0 0\nSPACING %g %g %g\nPOINT_DATA %d\n",
                              imax, jmax, kmax, h, h, h, N);
    const int slen = snprintf(shead, sizeof(shead), "SCALARS pressure double 1\nLOOKUP_TABLE default\n");
    const int vlen = snprintf(vhead, sizeof(vhead), "VECTORS velocity double\n");

    // byte positions of all parts - every process can compute them, no need to ask for the file size
    const MPI_Offset sdata = hlen + slen;                       // the pressure data
    const MPI_Offset vpos  = sdata + (MPI_Offset)N * 8 + 1;     // behind the data and a newline
    const MPI_Offset vdata = vpos + vlen;                       // the velocity data
    const MPI_Offset fend  = vdata + (MPI_Offset)N * 24;        // the final newline

    // the local block without ghost cells, and its place in the file
    MPI_Datatype bulk, fileScalar;
    int ghosted[3] = { kl + 2, jl + 2, il + 2 }, ones[3] = { 1, 1, 1 };
    MPI_Type_create_subarray(3, ghosted, lsize, ones, MPI_ORDER_C, MPI_DOUBLE, &bulk);
    MPI_Type_create_subarray(3, gsize, lsize, offset, MPI_ORDER_C, MPI_DOUBLE, &fileScalar);
    MPI_Type_commit(&bulk);
    MPI_Type_commit(&fileScalar);

    // the fields: pressure p = x + 2y + 3z, velocity (u, v, w) = (-(y - 1.15), x - 1.55, 0.1 z)
    // velocity as an array of structs (u, v, w) per point, bulk only - the order of the file
    double *vel = malloc(3 * (size_t)cnt * sizeof(double));
    size_t idx = 0;
    for (int k = 1; k <= kl; ++k)
        for (int j = 1; j <= jl; ++j)
            for (int i = 1; i <= il; ++i) {
                double x = (offset[2] + i - 1) * h, y = (offset[1] + j - 1) * h, z = (offset[0] + k - 1) * h;
                p[IDX(i, j, k)] = x + 2 * y + 3 * z;
                vel[idx++] = -(y - 1.15);
                vel[idx++] = x - 1.55;
                vel[idx++] = 0.1 * z;
            }

    if (rank == 0)
        MPI_File_delete(filename, MPI_INFO_NULL);
    MPI_Barrier(comm);
    MPI_File fh;
    MPI_File_open(comm, filename, MPI_MODE_WRONLY | MPI_MODE_CREATE, MPI_INFO_NULL, &fh);

    // 1. rank 0 writes the text parts at their positions (default view: bytes)
    if (rank == 0) {
        MPI_File_write_at(fh, 0,        header, hlen, MPI_BYTE, MPI_STATUS_IGNORE);
        MPI_File_write_at(fh, hlen,     shead,  slen, MPI_BYTE, MPI_STATUS_IGNORE);
        MPI_File_write_at(fh, vpos - 1, "\n",   1,    MPI_BYTE, MPI_STATUS_IGNORE);
        MPI_File_write_at(fh, vpos,     vhead,  vlen, MPI_BYTE, MPI_STATUS_IGNORE);
        MPI_File_write_at(fh, fend,     "\n",   1,    MPI_BYTE, MPI_STATUS_IGNORE);
    }

    // 2. pressure: every process writes its block, big-endian (external32), collectively
    MPI_File_set_view(fh, sdata, MPI_DOUBLE, fileScalar, "external32", MPI_INFO_NULL);
    MPI_File_write_all(fh, p, 1, bulk, MPI_STATUS_IGNORE);

    // 3. velocity: the etype is still a double, the filetype is built from vectors of 3 doubles
    MPI_Datatype vec3, fileVector;
    MPI_Type_contiguous(3, MPI_DOUBLE, &vec3);
    MPI_Type_create_subarray(3, gsize, lsize, offset, MPI_ORDER_C, vec3, &fileVector);
    MPI_Type_commit(&vec3);
    MPI_Type_commit(&fileVector);
    MPI_File_set_view(fh, vdata, MPI_DOUBLE, fileVector, "external32", MPI_INFO_NULL);
    MPI_File_write_all(fh, vel, cnt, vec3, MPI_STATUS_IGNORE);

    MPI_File_close(&fh);
    if (rank == 0)
        printf("%d x %d x %d processes wrote %s: %lld bytes\n", dims[0], dims[1], dims[2], filename, (long long)fend + 1);

    MPI_Type_free(&vec3);
    MPI_Type_free(&fileVector);
    free(vel);

    MPI_Type_free(&bulk);
    MPI_Type_free(&fileScalar);
    MPI_Comm_free(&comm);
    free(p);

    MPI_Finalize();
    return 0;
}
