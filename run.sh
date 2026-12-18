#!/bin/sh
cd "$(dirname "$0")" || exit 1
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4 VECLIB_MAXIMUM_THREADS=4
mkdir -p runs
if [ -f runs/runner.pid ] && kill -0 "$(cat runs/runner.pid)" 2>/dev/null; then
  echo "running $(cat runs/runner.pid)"
  exit 0
fi
rm -f runs/STOP
nohup .venv/bin/python -m useful.runner "$@" < /dev/null >> runs/runner.out 2>&1 &
echo $! > runs/runner.pid
echo $!
