# Examples

Here you will find some example setup files. The setup can be done using either C++ or using Python.

### Using C++

An example file can be copied to the `src` directory and renamed `mpm.cpp`.
(Alternatively, change the `CMakeLists.txt` files)

### Python

Simply run any Python file like this:
`PYTHONPATH=<path_to_matter>/build/python python3 my_example.py`

For a simple 2D soil heap on flat ground, run from the repository root:
`PYTHONPATH="$PWD/build/python" python3 examples/hill.py`
The particle frames are saved under `output/hill/`.

For a 3D soil mound on flat ground, enable `THREEDIM` in `src/tools.hpp`,
rebuild the Python bindings, then run:
`PYTHONPATH="$PWD/build/python" python3 examples/hill_3d.py`
The particle frames are saved under `output/hill_3d/`.

