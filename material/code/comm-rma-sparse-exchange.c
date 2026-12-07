#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <mpi.h>

int main(int argc, char *argv[]) {
    int rank, size;
    MPI_Init(&argc, &argv);
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);

    // every rank sends its rank number to one or two targets that it chooses itself -
    // the same targets as in the NBX example of the collectives notebook
    srand(rank + 1);
    int ntargets = 1 + rand() % 2;
    int targets[2];
    for (int k = 0; k < ntargets; ++k)
        targets[k] = (rank + 1 + rand() % (size - 1)) % size;  // any rank except myself

    // my window: box[0] counts the incoming messages, box[1 ... MAXIN] is the mailbox
    #define MAXIN 8
    int box[1 + MAXIN] = { 0 };
    MPI_Win win;
    MPI_Win_create(box, sizeof(box), sizeof(int), MPI_INFO_NULL, MPI_COMM_WORLD, &win);

    // epoch 1: reserve a slot in the mailbox of every target - the old counter value is my slot
    const int one = 1;
    int slot[2];
    MPI_Win_fence(0, win);
    for (int k = 0; k < ntargets; ++k)
        MPI_Fetch_and_op(&one, &slot[k], MPI_INT, targets[k], 0, MPI_SUM, win);
    MPI_Win_fence(0, win);                                       // now slot[] is valid

    // epoch 2: write the payload into the reserved slots
    for (int k = 0; k < ntargets; ++k) {
        if (slot[k] >= MAXIN) {
            fprintf(stderr, "rank %d: mailbox of rank %d is full\n", rank, targets[k]);
            MPI_Abort(MPI_COMM_WORLD, 1);
        }
        MPI_Put(&rank, 1, MPI_INT, targets[k], 1 + slot[k], 1, MPI_INT, win);
    }
    MPI_Win_fence(0, win);                                       // now my mailbox is complete

    char received[256] = "";
    int len = 0, nrecv = box[0];
    for (int i = 1; i <= nrecv; ++i)
        len += snprintf(received + len, sizeof received - len, " %d", box[i]);
    if (ntargets == 1)
        printf("rank %d: sent to %d,    received from%s\n", rank, targets[0], received);
    else
        printf("rank %d: sent to %d, %d, received from%s\n", rank, targets[0], targets[1], received);

    int counts[2] = { ntargets, nrecv }, totals[2];
    MPI_Reduce(counts, totals, 2, MPI_INT, MPI_SUM, 0, MPI_COMM_WORLD);
    if (rank == 0)
        printf("rank 0: %d messages sent, %d received in total\n", totals[0], totals[1]);

    MPI_Win_free(&win);

    MPI_Finalize();
    return 0;
}
