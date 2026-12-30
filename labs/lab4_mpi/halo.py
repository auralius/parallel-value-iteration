"""Lab 4: exchange only the boundary rows. Edit this file only.

Every rank owns a block of rows and stores two extra "halo" rows:

    J[0]        copy of the last row of the rank above
    J[1:-1]     my own rows
    J[-1]       copy of the first row of the rank below

"up" and "down" are the neighbouring rank numbers. At the top and bottom of the
map there is no neighbour: the number is then MPI.PROC_NULL, and MPI skips that
transfer by itself. You do not need an if statement for it.
"""
from mpi4py import MPI


def exchange_halo(comm, J, up, down):
    """TODO 1: fill J[0] and J[-1] with the neighbours' rows.

    Two calls to comm.Sendrecv are enough:
        comm.Sendrecv(row_to_send, dest=..., recvbuf=row_to_fill, source=...)
    First send my first own row up, and receive from below.
    Then send my last own row down, and receive from above.
    """
    raise NotImplementedError


def everyone_is_done(comm, changed):
    """TODO 2: changed is True if one of MY rows changed in this sweep.

    Return True only if no rank has changed. Every rank must get the same answer.
    Hint: comm.allreduce(value, op=MPI.LOR), where LOR means "logical or"
    """
    raise NotImplementedError
