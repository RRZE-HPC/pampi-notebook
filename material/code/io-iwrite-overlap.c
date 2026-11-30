#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <mpi.h>
#include <string.h>

int main(int argc, char *argv[]) {
    int rank, size;
    MPI_Init(&argc, &argv);
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);

    const int NR = 256, NC = 4096;                  // the field: NR x NC doubles (8 MiB)
    const int STEPS = 30, EVERY = 10, SWEEPS = 20;  // time steps, checkpoint interval, sweeps per time step

    // 2D block decomposition and the filetype of the own block, as in io-array-write.c
    int dims[2] = { 0, 0 };
    MPI_Dims_create(size, 2, dims);
    const int pr = rank / dims[1], pc = rank % dims[1];
    #define SIZE_OF(c, n, p)  ((n) / (p) + ((c) < (n) % (p) ? 1 : 0))
    #define START_OF(c, n, p) ((c) * ((n) / (p)) + ((c) < (n) % (p) ? (c) : (n) % (p)))
    int sizes[2]    = { NR, NC };
    int subsizes[2] = { SIZE_OF(pr, NR, dims[0]), SIZE_OF(pc, NC, dims[1]) };
    int starts[2]   = { START_OF(pr, NR, dims[0]), START_OF(pc, NC, dims[1]) };
    const int n = subsizes[0] * subsizes[1];
    MPI_Datatype filetype;
    MPI_Type_create_subarray(2, sizes, subsizes, starts, MPI_ORDER_C, MPI_DOUBLE, &filetype);
    MPI_Type_commit(&filetype);

    double *u    = malloc((size_t)n * sizeof(double));   // the field the solver works on
    double *ckpt = malloc((size_t)n * sizeof(double));   // a copy that is written while u changes

    const char *names[] = { "blocking    write_at_all", "split       write_at_all_begin/end", "nonblocking iwrite_at_all" };
    for (int v = 0; v < 3; ++v) {
        char filename[64];
        snprintf(filename, sizeof(filename), "data/io-ckpt-%d.dat", v);
        if (rank == 0)
            MPI_File_delete(filename, MPI_INFO_NULL);
        MPI_Barrier(MPI_COMM_WORLD);
        MPI_File fh;
        MPI_File_open(MPI_COMM_WORLD, filename, MPI_MODE_WRONLY | MPI_MODE_CREATE, MPI_INFO_NULL, &fh);
        MPI_File_set_view(fh, 0, MPI_DOUBLE, filetype, "native", MPI_INFO_NULL);

        // initial state: the global index
        for (int i = 0; i < subsizes[0]; ++i)
            for (int j = 0; j < subsizes[1]; ++j)
                u[i * subsizes[1] + j] = (double)(starts[0] + i) * NC + starts[1] + j;

        MPI_Request request = MPI_REQUEST_NULL;     // the pending nonblocking write (variant 2)
        int split_active = 0;                       // a pending split collective (variant 1)
        double t_io = 0.0, t;
        MPI_Barrier(MPI_COMM_WORLD);
        const double t0 = MPI_Wtime();

        for (int step = 1; step <= STEPS; ++step) {
            // the "computation": SWEEPS passes over the field, each adds 1
            for (int s = 0; s < SWEEPS; ++s) {
                for (int k = 0; k < n; ++k)
                    u[k] += 1.0;
                if (request != MPI_REQUEST_NULL) {  // drive the nonblocking write forward
                    int done;
                    t = MPI_Wtime();
                    MPI_Test(&request, &done, MPI_STATUS_IGNORE);
                    t_io += MPI_Wtime() - t;
                }
            }
            if (step % EVERY != 0)
                continue;

            // checkpoint: the previous one must be complete before ckpt is overwritten
            t = MPI_Wtime();
            if (v == 0) {
                MPI_File_write_at_all(fh, 0, u, n, MPI_DOUBLE, MPI_STATUS_IGNORE);
            } else if (v == 1) {
                if (split_active)
                    MPI_File_write_at_all_end(fh, ckpt, MPI_STATUS_IGNORE);
                memcpy(ckpt, u, (size_t)n * sizeof(double));
                MPI_File_write_at_all_begin(fh, 0, ckpt, n, MPI_DOUBLE);
                split_active = 1;
            } else {
                MPI_Wait(&request, MPI_STATUS_IGNORE);   // returns at once for MPI_REQUEST_NULL
                memcpy(ckpt, u, (size_t)n * sizeof(double));
                MPI_File_iwrite_at_all(fh, 0, ckpt, n, MPI_DOUBLE, &request);
            }
            t_io += MPI_Wtime() - t;
        }

        // complete the last checkpoint
        t = MPI_Wtime();
        if (split_active)
            MPI_File_write_at_all_end(fh, ckpt, MPI_STATUS_IGNORE);
        MPI_Wait(&request, MPI_STATUS_IGNORE);
        t_io += MPI_Wtime() - t;
        MPI_File_close(&fh);
        double t_total = MPI_Wtime() - t0, tmax[2], tloc[2] = { t_total, t_io };
        MPI_Reduce(tloc, tmax, 2, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);
        if (rank == 0)
            printf("%-34s total %7.1f ms, in I/O calls %7.1f ms\n", names[v], 1e3 * tmax[0], 1e3 * tmax[1]);
    }

    MPI_Type_free(&filetype);
    free(u);
    free(ckpt);

    MPI_Finalize();
    return 0;
}
