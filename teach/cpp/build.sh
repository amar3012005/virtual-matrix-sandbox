#!/bin/sh
# Builds teach/_inekf*.so: pybind11 wrapper around Ross Hartley's contact-aided invariant EKF (BSD-3) with Eigen 3.4 headers.
# Sources: git clone --depth 1 https://github.com/RossHartley/invariant-ekf.git  and  git clone --depth 1 --branch 3.4.0 https://gitlab.com/libeigen/eigen.git
# into third_party/inekf_src/.  Needs `uv pip install pybind11` in the venv.  Run from virtual-matrix-sandbox/.
S=third_party/inekf_src/invariant-ekf; EXT=$(.venv/bin/python -c "import sysconfig;print(sysconfig.get_config_var('EXT_SUFFIX'))")
clang++ -O3 -std=c++14 -shared -fPIC -undefined dynamic_lookup -I $S/include -I third_party/inekf_src/eigen $(.venv/bin/python -m pybind11 --includes) \
  teach/cpp/inekf_py.cpp $S/src/InEKF.cpp $S/src/LieGroup.cpp $S/src/NoiseParams.cpp $S/src/RobotState.cpp -o teach/_inekf$EXT
