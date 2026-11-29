from setuptools import setup
from torch.utils.cpp_extension import (
    BuildExtension,
    CppExtension,
    CUDAExtension,
)


setup(
    name="torch_nndistance",
    ext_modules=[
        CUDAExtension(
            "torch_nndistance_aten",
            ["src/nnd_cuda.cpp", "src/nnd_cuda_kernel.cu"],
        )
    ],
    cmdclass={"build_ext": BuildExtension},
    packages=["torch_nndistance"],
    classifiers=["Programming Language :: Python :: 3"],
)
