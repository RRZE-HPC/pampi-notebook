#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <mpi.h>

int main(int argc, char *argv[]) {
    int rank, size;
    MPI_Init(&argc, &argv);
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);

    const char *filename = "data/does-not-exist.dat";
    MPI_File fh;

    // the default for files: errors are returned
    int err = MPI_File_open(MPI_COMM_WORLD, filename, MPI_MODE_RDONLY, MPI_INFO_NULL, &fh);
    if (err != MPI_SUCCESS) {
        char msg[MPI_MAX_ERROR_STRING];
        int len, cls;
        MPI_Error_class(err, &cls);
        MPI_Error_string(err, msg, &len);
        if (rank == 0)
            printf("MPI_File_open failed, class %s: %s\n", cls == MPI_ERR_NO_SUCH_FILE ? "MPI_ERR_NO_SUCH_FILE" : "other", msg);
    }

    // make I/O errors fatal, like communication errors
    MPI_File_set_errhandler(MPI_FILE_NULL, MPI_ERRORS_ARE_FATAL);
    MPI_File_open(MPI_COMM_WORLD, filename, MPI_MODE_RDONLY, MPI_INFO_NULL, &fh);
    printf("rank %d: never reached\n", rank);

    MPI_Finalize();
    return 0;
}
