#!/bin/bash
# Source this file in the launcher and in compute jobs.
if [ -r /polusfs/setenv/setup.OpenMPI ]; then
    source /polusfs/setenv/setup.OpenMPI
elif type module >/dev/null 2>&1; then
    module load OpenMPI
fi
export OMPI_CC=gcc OMPI_CXX=g++
export OMP_DYNAMIC=FALSE OMP_PROC_BIND=FALSE
export OMPI_MCA_hwloc_base_binding_policy=none
