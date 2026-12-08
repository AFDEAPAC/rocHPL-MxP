/* ---------------------------------------------------------------------
 * -- High Performance Computing Linpack Benchmark (HPL)
 *    HPL - 2.2 - February 24, 2016
 *    Antoine P. Petitet
 *    University of Tennessee, Knoxville
 *    Innovative Computing Laboratory
 *    (C) Copyright 2000-2008 All Rights Reserved
 *
 *    Modified by: Noel Chalmers
 *    (C) 2018-2022 Advanced Micro Devices, Inc.
 *    See the rocHPL/LICENCE file for details.
 *
 *    SPDX-License-Identifier: (BSD-3-Clause)
 * ---------------------------------------------------------------------
 */
#ifndef HPLMXP_COMM_HPP
#define HPLMXP_COMM_HPP
/*
 * ---------------------------------------------------------------------
 * Include files
 * ---------------------------------------------------------------------
 */
#include "hplmxp_pmisc.hpp"

/* HPLMXP_bcast_chunk_bytes below uses getenv/atol, printf and
 * MPI_Comm_rank. They arrive today through hplmxp_pmisc.hpp, but through
 * two levels of transitive include -- name them here so a cleanup of
 * those headers cannot break this one. */
#include <cstdio>
#include <cstdlib>
#include <mpi.h>

/*
 * ---------------------------------------------------------------------
 * #typedefs and data structures
 * ---------------------------------------------------------------------
 */
typedef enum {
  HPLMXP_1RING   = 401, /* Unidirectional ring */
  HPLMXP_1RING_M = 402, /* Unidirectional ring (modified) */
  HPLMXP_2RING   = 403, /* Bidirectional ring */
  HPLMXP_2RING_M = 404, /* Bidirectional ring (modified) */
  HPLMXP_BLONG   = 405, /* long broadcast */
  HPLMXP_BLONG_M = 406, /* long broadcast (modified) */
} HPLMXP_T_TOP;

typedef MPI_Op HPLMXP_T_OP;

/* Broadcast pipeline grain, shared by the four chunked ring variants so they
 * cannot drift apart. The 2 MB default is unchanged when
 * HPLMXP_BCAST_CHUNK_KB is unset. An isolated ring shows a fixed per-chunk
 * cost that does not scale with chunk size, so at 2 MB a significant fraction
 * of each chunk's time is overhead rather than transfer; the curve flattens
 * an order of magnitude higher and turns back down beyond that.
 *
 * The value is read once on the first broadcast, after MPI_Init, and every
 * rank must agree on it: the ring sizes each MPI_Irecv from its own
 * chunk_size and never calls MPI_Get_count, so a rank that disagreed would
 * truncate or hang rather than fail. srun --export=ALL and mpirun -x both
 * carry it to every rank; the report below makes a mismatch visible. */
inline int HPLMXP_bcast_chunk_bytes() {
  static const int bytes = [] {
    const char* e = getenv("HPLMXP_BCAST_CHUNK_KB");
    /* 4 KB floor keeps chunk_size >= 512 elements at 8 bytes; 256 MB ceiling
     * keeps kb * 1024 inside int, which matters because chunk_size is an int
     * that then meets size_t in chunk_size / sizeof(T). */
    const long kb  = (e && *e) ? atol(e) : 0;
    const bool ok  = (kb >= 4 && kb <= 262144);
    const int  val = ok ? int(kb * 1024) : (1 << 21);
    int rank = 0;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    if(rank == 0) {
      if(e && *e && !ok)
        printf("HPLMXP bcast chunk: HPLMXP_BCAST_CHUNK_KB=%s out of [4, 262144], using 2048 KB\n", e);
      else
        printf("HPLMXP bcast chunk: %d KB%s\n", val >> 10, (e && *e) ? "" : " (default)");
    }
    return val;
  }();
  return bytes;
}

#define HPLMXP_SUM MPI_SUM
#define HPLMXP_MAX MPI_MAX
#define HPLMXP_MIN MPI_MIN

template <typename T>
struct Mpi_type_wrappe {};

template <>
struct Mpi_type_wrappe<int> {
  operator MPI_Datatype() { return MPI_INT; }
};

template <>
struct Mpi_type_wrappe<__half> {
  operator MPI_Datatype() { return MPI_SHORT; }
};

template <>
struct Mpi_type_wrappe<float> {
  operator MPI_Datatype() { return MPI_FLOAT; }
};

template <>
struct Mpi_type_wrappe<double> {
  operator MPI_Datatype() { return MPI_DOUBLE; }
};

template <typename F>
struct T2MPI {
  static Mpi_type_wrappe<F> type;
};

template <typename F>
Mpi_type_wrappe<F> T2MPI<F>::type;

/*
 * ---------------------------------------------------------------------
 * #define macro constants
 * ---------------------------------------------------------------------
 */
#define HPLMXP_FAILURE 0
#define HPLMXP_SUCCESS 1
/*
 * ---------------------------------------------------------------------
 * comm function prototypes
 * ---------------------------------------------------------------------
 */

template <typename T>
int HPLMXP_bcast(T*, int, int, MPI_Comm, HPLMXP_T_TOP top);
template <typename T>
int HPLMXP_bcast_1ring(T* SBUF, int SCOUNT, int ROOT, MPI_Comm COMM);
template <typename T>
int HPLMXP_bcast_1rinM(T* SBUF, int SCOUNT, int ROOT, MPI_Comm COMM);
template <typename T>
int HPLMXP_bcast_2ring(T* SBUF, int SCOUNT, int ROOT, MPI_Comm COMM);
template <typename T>
int HPLMXP_bcast_2rinM(T* SBUF, int SCOUNT, int ROOT, MPI_Comm COMM);
template <typename T>
int HPLMXP_bcast_blong(T* SBUF, int SCOUNT, int ROOT, MPI_Comm COMM);
template <typename T>
int HPLMXP_bcast_blonM(T* SBUF, int SCOUNT, int ROOT, MPI_Comm COMM);

template <typename T>
int HPLMXP_all_reduce(T*, const int, const HPLMXP_T_OP, MPI_Comm);

template <typename T>
int HPLMXP_broadcast(T* BUFFER, const int COUNT, const int ROOT, MPI_Comm COMM);

int HPLMXP_barrier(MPI_Comm COMM);

#endif
/*
 * End of hpl_comm.hpp
 */
