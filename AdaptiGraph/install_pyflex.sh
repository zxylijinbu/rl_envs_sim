#!/bin/bash

# Fixed PyFleX installation script
# This script compiles PyFleX using the current conda environment's Python

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

echo "Installing PyFleX from: $SCRIPT_DIR"

# Get conda environment path - handle both direct and sudo execution
if [ -z "$CONDA_PREFIX" ]; then
    # Try to get from user's environment
    CONDA_ENV_PATH="/home/linda/miniconda3/envs/hil-serl"
    PYTHON_VERSION="3.10"
    echo "Using hardcoded conda path: $CONDA_ENV_PATH"
else
    CONDA_ENV_PATH="$CONDA_PREFIX"
    PYTHON_VERSION=$(python -c "import sys; print(f'{sys.version_info.major}.{sys.version_info.minor}')")
fi
PYBIND11_CMAKE_DIR="${CONDA_ENV_PATH}/lib/python${PYTHON_VERSION}/site-packages/pybind11/share/cmake/pybind11"

echo "Using conda environment: $CONDA_ENV_PATH"
echo "Python version: $PYTHON_VERSION"
echo "pybind11 cmake dir: $PYBIND11_CMAKE_DIR"

# Compile pyflex in docker image using conda Python
sudo docker run \
    -v ${SCRIPT_DIR}/PyFleX:/workspace/PyFleX \
    -v ${CONDA_ENV_PATH}:/workspace/anaconda \
    -v /tmp/.X11-unix:/tmp/.X11-unix \
    --gpus all \
    -e DISPLAY=$DISPLAY \
    -e QT_X11_NO_MITSHM=1 \
    -it xingyu/softgym:latest bash \
    -c "cd /workspace/PyFleX && \
        export PYFLEXROOT=/workspace/PyFleX && \
        export LD_LIBRARY_PATH=\$PYFLEXROOT/external/SDL2-2.0.4/lib/x64:\$LD_LIBRARY_PATH && \
        cd bindings && \
        mkdir -p build && \
        cd build && \
        rm -rf * && \
        /usr/bin/cmake -DPYTHON_EXECUTABLE=/workspace/anaconda/bin/python \
            -Dpybind11_DIR=/workspace/anaconda/lib/python${PYTHON_VERSION}/site-packages/pybind11/share/cmake/pybind11 .. && \
        make -j"

# Check if compilation succeeded
if [ -f "${SCRIPT_DIR}/PyFleX/bindings/build/pyflex.cpython"*".so" ]; then
    echo ""
    echo "========================================"
    echo "PyFleX compiled successfully!"
    echo "========================================"
    
    # Add to bashrc if not already present
    if ! grep -q "PYFLEXROOT" ~/.bashrc; then
        echo "" >> ~/.bashrc
        echo "# PyFleX" >> ~/.bashrc
        echo "export PYFLEXROOT=${SCRIPT_DIR}/PyFleX" >> ~/.bashrc
        echo 'export PYTHONPATH=${PYFLEXROOT}/bindings/build:$PYTHONPATH' >> ~/.bashrc
        echo 'export LD_LIBRARY_PATH=${PYFLEXROOT}/external/SDL2-2.0.4/lib/x64:$LD_LIBRARY_PATH' >> ~/.bashrc
        echo "" >> ~/.bashrc
        echo "Environment variables added to ~/.bashrc"
    else
        echo "Environment variables already in ~/.bashrc"
    fi
    
    echo ""
    echo "Please run: source ~/.bashrc"
    echo "Then test with: python -c 'import pyflex; print(\"Success!\")'"
else
    echo ""
    echo "========================================"
    echo "Compilation may have failed. Check errors above."
    echo "========================================"
fi

