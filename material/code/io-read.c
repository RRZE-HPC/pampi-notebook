#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <mpi.h>

int main(int argc, char *argv[]) {
    int rank, size;
    MPI_Init(&argc, &argv);
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);

    MPI_File fh;
    MPI_File_open(MPI_COMM_WORLD, "data/io-blocks.dat", MPI_MODE_RDONLY, MPI_INFO_NULL, &fh);
    MPI_File_set_view(fh, 0, MPI_INT, MPI_INT, "native", MPI_INFO_NULL);   // offsets in ints

    int buf[8], count;
    MPI_Status status;
    MPI_Offset pos;

    // individual file pointer: rank r starts at int 8 r
    MPI_File_seek(fh, 8 * rank, MPI_SEEK_SET);
    MPI_File_read(fh, buf, 5, MPI_INT, &status);
    MPI_File_get_position(fh, &pos);
    printf("rank %d: read     %3d %3d %3d %3d %3d, file pointer now at %lld\n",
           rank, buf[0], buf[1], buf[2], buf[3], buf[4], (long long)pos);

    // explicit offset near the end of the file: fewer elements than requested, no error
    MPI_File_read_at(fh, 14, buf, 8, MPI_INT, &status);
    MPI_Get_count(&status, MPI_INT, &count);
    MPI_File_get_position(fh, &pos);
    printf("rank %d: read_at  %d of 8 ints from offset 14, file pointer still at %lld\n", rank, count, (long long)pos);

    MPI_File_close(&fh);

    MPI_Finalize();
    return 0;
}
