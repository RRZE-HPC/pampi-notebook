#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <mpi.h>

int main(int argc, char *argv[]) {
    int rank, size;
    MPI_Init(&argc, &argv);
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);

    // the view of the worked example: a 16-byte header, then every 4th int, starting at int `rank`
    int group = 4, one = 1, first = rank % 4;
    MPI_Datatype filetype;
    MPI_Type_create_subarray(1, &group, &one, &first, MPI_ORDER_C, MPI_INT, &filetype);
    MPI_Type_commit(&filetype);

    // a scratch file: it is deleted again when it is closed
    MPI_File fh;
    MPI_File_open(MPI_COMM_WORLD, "data/io-offsets.dat", MPI_MODE_RDWR | MPI_MODE_CREATE | MPI_MODE_DELETE_ON_CLOSE,
                  MPI_INFO_NULL, &fh);
    MPI_File_set_view(fh, 16, MPI_INT, filetype, "native", MPI_INFO_NULL);

    MPI_Aint extent;
    MPI_File_get_type_extent(fh, filetype, &extent);

    char line[128];
    int len = snprintf(line, sizeof(line), "rank %d: filetype extent %ld bytes; offset -> byte:", rank, (long)extent);
    for (MPI_Offset k = 0; k < 4; ++k) {
        MPI_Offset byte;
        MPI_File_get_byte_offset(fh, k, &byte);
        len += snprintf(line + len, sizeof(line) - len, "  %lld -> %lld", (long long)k, (long long)byte);
    }
    printf("%s\n", line);

    MPI_File_close(&fh);
    MPI_Type_free(&filetype);

    MPI_Finalize();
    return 0;
}
