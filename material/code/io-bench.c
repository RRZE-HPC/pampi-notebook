#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <mpi.h>

int main(int argc, char *argv[]) {
    int rank, size;
    MPI_Init(&argc, &argv);
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);

    const int NR = 1024, NC = 1024;                 // global array of doubles
    int dims[2] = { 0, 0 };
    MPI_Dims_create(size, 2, dims);
    #define SIZE_OF(c, n, p)  ((n) / (p) + ((c) < (n) % (p) ? 1 : 0))
    #define START_OF(c, n, p) ((c) * ((n) / (p)) + ((c) < (n) % (p) ? (c) : (n) % (p)))
    #define BLOCK(r, sub, st) do {                                                  \
            int pr_ = (r) / dims[1], pc_ = (r) % dims[1];                           \
            sub[0] = SIZE_OF(pr_, NR, dims[0]);  sub[1] = SIZE_OF(pc_, NC, dims[1]);  \
            st[0] = START_OF(pr_, NR, dims[0]); st[1] = START_OF(pc_, NC, dims[1]);  \
        } while (0)

    int sizes[2] = { NR, NC }, subsizes[2], starts[2];
    BLOCK(rank, subsizes, starts);
    const int n = subsizes[0] * subsizes[1];
    double *block = malloc((size_t)n * sizeof(double));
    for (int i = 0; i < subsizes[0]; ++i)
        for (int j = 0; j < subsizes[1]; ++j)
            block[i * subsizes[1] + j] = (double)(starts[0] + i) * NC + starts[1] + j;

    MPI_Datatype filetype;
    MPI_Type_create_subarray(2, sizes, subsizes, starts, MPI_ORDER_C, MPI_DOUBLE, &filetype);
    MPI_Type_commit(&filetype);

    const char *names[] = { "gather + fwrite on rank 0", "MPI_File_write", "MPI_File_write_all" };
    for (int v = 0; v < 3; ++v) {
        char filename[64];
        snprintf(filename, sizeof(filename), "data/io-bench-%d.dat", v);
        if (rank == 0)
            MPI_File_delete(filename, MPI_INFO_NULL);
        MPI_Barrier(MPI_COMM_WORLD);
        double t0 = MPI_Wtime();

        if (v == 0) {
            if (rank == 0) {
                // receive every block directly into its place in the global array, then write sequentially
                double *full = malloc((size_t)NR * NC * sizeof(double));
                for (int r = 0; r < size; ++r) {
                    int sub[2], st[2];
                    BLOCK(r, sub, st);
                    MPI_Datatype t;
                    MPI_Type_create_subarray(2, sizes, sub, st, MPI_ORDER_C, MPI_DOUBLE, &t);
                    MPI_Type_commit(&t);
                    if (r == 0)
                        MPI_Sendrecv(block, n, MPI_DOUBLE, 0, 0, full, 1, t, 0, 0, MPI_COMM_SELF, MPI_STATUS_IGNORE);
                    else
                        MPI_Recv(full, 1, t, r, 0, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
                    MPI_Type_free(&t);
                }
                FILE *f = fopen(filename, "wb");
                fwrite(full, sizeof(double), (size_t)NR * NC, f);
                fclose(f);
                free(full);
            } else {
                MPI_Send(block, n, MPI_DOUBLE, 0, 0, MPI_COMM_WORLD);
            }
        } else {
            MPI_File fh;
            MPI_File_open(MPI_COMM_WORLD, filename, MPI_MODE_WRONLY | MPI_MODE_CREATE, MPI_INFO_NULL, &fh);
            MPI_File_set_view(fh, 0, MPI_DOUBLE, filetype, "native", MPI_INFO_NULL);
            if (v == 1)
                MPI_File_write(fh, block, n, MPI_DOUBLE, MPI_STATUS_IGNORE);
            else
                MPI_File_write_all(fh, block, n, MPI_DOUBLE, MPI_STATUS_IGNORE);
            MPI_File_close(&fh);
        }

        MPI_Barrier(MPI_COMM_WORLD);
        double t = MPI_Wtime() - t0;
        if (rank == 0) {
            printf("%-28s %8.2f ms  %8.0f MB/s\n", names[v], 1e3 * t, 1e-6 * NR * NC * sizeof(double) / t);
            MPI_File_delete(filename, MPI_INFO_NULL);
        }
    }

    MPI_Type_free(&filetype);
    free(block);

    MPI_Finalize();
    return 0;
}
