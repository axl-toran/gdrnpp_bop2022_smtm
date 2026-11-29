import os

if os.path.exists("/usr/include/ceres/ceres.h"):
    # system ceres, e.g. `sudo apt install libceres-dev` (ceres >= 2.0 needs c++17)
    include_flags = "-I /usr/include/eigen3"
    std = "c++17"
    extra_objects = []
    libraries = ["ceres", "glog", "stdc++"]
else:
    # bundled ceres 1.14 headers + libs built by build_ceres.sh
    ceres_include = "./include"
    eigen_include = "./include/eigen3"
    include_flags = "-I {} -I {}".format(ceres_include, eigen_include)
    std = "c++11"
    extra_objects = ["./lib/libceres.so", "./lib/libglog.so"]
    libraries = ["stdc++"]

os.system(
    "g++ -shared src/uncertainty_pnp.cpp -c -o src/uncertainty_pnp.cpp.o -fopenmp -fPIC -O2 -std={} {}".format(
        std, include_flags
    )
)

from cffi import FFI

ffibuilder = FFI()


with open(os.path.join(os.path.dirname(__file__), "src/ext.h")) as f:
    ffibuilder.cdef(f.read())

ffibuilder.set_source(
    "_ext",
    """
    #include "src/ext.h"
    """,
    extra_objects=["src/uncertainty_pnp.cpp.o"] + extra_objects,
    libraries=libraries,
)


if __name__ == "__main__":
    ffibuilder.compile(verbose=True)
    os.system("rm src/*.o")
    os.system("rm *.o")
