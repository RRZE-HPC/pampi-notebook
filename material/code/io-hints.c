#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <mpi.h>

int main(int argc, char *argv[]) {
    int rank, size;
    MPI_Init(&argc, &argv);
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);

    // a checkpoint: the global NR x NC array of doubles, distributed in 2D blocks, in one file
    const char *filename = "data/io-checkpoint.dat";
    const int NR = 1024, NC = 1024;                     // 8 MiB here - on a cluster, think of 100s of GiB

    int dims[2] = { 0, 0 };
    MPI_Dims_create(size, 2, dims);
    const int pr = rank / dims[1], pc = rank % dims[1];
    #define SIZE_OF(c, n, p)  ((n) / (p) + ((c) < (n) % (p) ? 1 : 0))
    #define START_OF(c, n, p) ((c) * ((n) / (p)) + ((c) < (n) % (p) ? (c) : (n) % (p)))
    int sizes[2]    = { NR, NC };
    int subsizes[2] = { SIZE_OF(pr, NR, dims[0]), SIZE_OF(pc, NC, dims[1]) };
    int starts[2]   = { START_OF(pr, NR, dims[0]), START_OF(pc, NC, dims[1]) };
    const int n = subsizes[0] * subsizes[1];
    double *block = malloc((n > 0 ? n : 1) * sizeof(double));
    for (int i = 0; i < subsizes[0]; ++i)
        for (int j = 0; j < subsizes[1]; ++j)
            block[i * subsizes[1] + j] = (starts[0] + i) * NC + starts[1] + j;

    MPI_Datatype filetype;
    MPI_Type_create_subarray(2, sizes, subsizes, starts, MPI_ORDER_C, MPI_DOUBLE, &filetype);
    MPI_Type_commit(&filetype);

    // a new file, so that the striping hints can take effect
    if (rank == 0)
        MPI_File_delete(filename, MPI_INFO_NULL);
    MPI_Barrier(MPI_COMM_WORLD);

    MPI_Info info;
    MPI_Info_create(&info);
    // reserved by the MPI standard - understood by ROMIO and OMPIO
    MPI_Info_set(info, "striping_factor", "4");         // Lustre: stripe the new file over 4 OSTs ...
    MPI_Info_set(info, "striping_unit", "1048576");     // ... in stripes of 1 MiB
    MPI_Info_set(info, "cb_nodes", "4");                // 4 aggregators, on a cluster one per node ...
    MPI_Info_set(info, "cb_buffer_size", "1048576");    // ... each collects one whole stripe per step
    // reserved as well - but ROMIO ignores it, and OMPIO only acts on "false"
    MPI_Info_set(info, "collective_buffering", "true");
    // ROMIO's own key for two-phase writes - OMPIO ignores it
    MPI_Info_set(info, "romio_cb_write", "enable");

    MPI_File fh;
    MPI_File_open(MPI_COMM_WORLD, filename, MPI_MODE_WRONLY | MPI_MODE_CREATE, info, &fh);
    MPI_Info_free(&info);                               // the file has its own copy
    MPI_File_set_view(fh, 0, MPI_DOUBLE, filetype, "native", MPI_INFO_NULL);
    MPI_File_write_all(fh, block, n, MPI_DOUBLE, MPI_STATUS_IGNORE);

    // the hints actually in use
    MPI_Info used;
    MPI_File_get_info(fh, &used);
    if (rank == 0) {
        int nkeys;
        MPI_Info_get_nkeys(used, &nkeys);
        printf("%d hints in use:\n", nkeys);
        for (int k = 0; k < nkeys; ++k) {
            char key[MPI_MAX_INFO_KEY + 1], value[256];
            int len = sizeof(value), flag;
            MPI_Info_get_nthkey(used, k, key);
            MPI_Info_get_string(used, key, &len, value, &flag);
            printf("  %-24s = %s\n", key, value);
        }

        // are our hints reported? (missing: ignored - present: not necessarily used, see below)
        const char *keys[] = { "striping_factor", "cb_nodes", "collective_buffering", "romio_cb_write" };
        for (int k = 0; k < 4; ++k) {
            char value[256];
            int len = sizeof(value), flag;
            MPI_Info_get_string(used, keys[k], &len, value, &flag);
            printf("%-21s -> %s\n", keys[k], flag ? value : "(not reported)");
        }
    }
    MPI_Info_free(&used);
    MPI_File_close(&fh);
    MPI_Type_free(&filetype);
    free(block);

    MPI_Finalize();
    return 0;
}
