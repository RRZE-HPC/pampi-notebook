#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <mpi.h>

int main(int argc, char *argv[]) {
    int rank, size;
    MPI_Init(&argc, &argv);
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);

    // MPI_INFO_ENV describes how the program was started; it is predefined, so work on a copy
    MPI_Info info;
    MPI_Info_dup(MPI_INFO_ENV, &info);
    MPI_Info_set(info, "my_key", "my value");       // keys and values are strings

    // look up single keys: flag tells whether the key exists
    char value[256];
    int len = sizeof(value), flag;
    MPI_Info_get_string(info, "maxprocs", &len, value, &flag);
    if (rank == 0) printf("maxprocs    -> %s\n", flag ? value : "(not set)");
    len = sizeof(value);
    MPI_Info_get_string(info, "no_such_key", &len, value, &flag);
    if (rank == 0) printf("no_such_key -> %s\n", flag ? value : "(not set)");

    // iterate over all keys
    int nkeys;
    MPI_Info_get_nkeys(info, &nkeys);
    if (rank == 0) {
        printf("%d keys:\n", nkeys);
        for (int k = 0; k < nkeys; ++k) {
            char key[MPI_MAX_INFO_KEY + 1];
            len = sizeof(value);
            MPI_Info_get_nthkey(info, k, key);
            MPI_Info_get_string(info, key, &len, value, &flag);
            printf("  %-24s = %.50s%s\n", key, value, len > 51 ? " ..." : "");
        }
    }
    MPI_Info_free(&info);

    MPI_Finalize();
    return 0;
}
