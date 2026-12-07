#include <stdio.h>
#include <mpi.h>

// a "library" routine: rank 2 sends a result to rank 1, which accepts it from any source;
// the library knows nothing about the messages of the application
static void library_exchange(MPI_Comm comm) {
    int rank, value = 42;
    MPI_Comm_rank(comm, &rank);
    if (rank == 2) {
        MPI_Send(&value, 1, MPI_INT, 1, 0, comm);
    } else if (rank == 1) {
        MPI_Status status;
        MPI_Recv(&value, 1, MPI_INT, MPI_ANY_SOURCE, 0, comm, &status);
        printf("  library     received %4d from rank %d\n", value, status.MPI_SOURCE);
    }
}

// the application: rank 0 sends 1000 to rank 1, then everybody calls the library;
// rank 1 receives the application's message after the library call - so the send is
// nonblocking, a blocking MPI_Send() would rely on buffering and could deadlock
static void application(MPI_Comm libcomm) {
    int rank, value = 1000;
    MPI_Request req = MPI_REQUEST_NULL;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    if (rank == 0)
        MPI_Isend(&value, 1, MPI_INT, 1, 0, MPI_COMM_WORLD, &req);
    MPI_Barrier(MPI_COMM_WORLD);

    library_exchange(libcomm);
    MPI_Wait(&req, MPI_STATUS_IGNORE);

    if (rank == 1) {
        MPI_Status status;
        MPI_Recv(&value, 1, MPI_INT, MPI_ANY_SOURCE, 0, MPI_COMM_WORLD, &status);
        printf("  application received %4d from rank %d\n", value, status.MPI_SOURCE);
    }
    MPI_Barrier(MPI_COMM_WORLD);
}

int main(int argc, char *argv[]) {
    int rank, size;
    MPI_Init(&argc, &argv);
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);
    if (size != 3) {
        if (rank == 0)
            fprintf(stderr, "This example requires exactly 3 processes, got %d\n", size);
        MPI_Abort(MPI_COMM_WORLD, 1);
    }

    if (rank == 1)
        printf("library on MPI_COMM_WORLD:\n");
    application(MPI_COMM_WORLD);

    MPI_Comm libcomm;
    MPI_Comm_dup(MPI_COMM_WORLD, &libcomm);         // what a library should do when it is initialized
    if (rank == 1)
        printf("library on its own duplicate of MPI_COMM_WORLD:\n");
    application(libcomm);
    MPI_Comm_free(&libcomm);

    MPI_Finalize();
    return 0;
}
