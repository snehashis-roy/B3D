# Experimental Linux command-line port

This is an **unverified port in progress**. The build and B3D compression/decompression have not been tested: the development environment had no CUDA compiler, GPU, HDF5 development files, CMake, or h5py. Do not use for important data until you build and validate it against known files. The upstream documentation supports HDF5 1.8.15+ but expressly excludes HDF5 1.10.x; compatibility with any other version is unverified. Upstream targets CUDA 8 / 10; modern CUDA compatibility is unknown.

On a Linux system with an NVIDIA GPU, compatible driver and CUDA toolkit, a C++ compiler, CMake, HDF5 C and high-level development libraries, Python 3 and h5py, try:

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=<your_cuda_compute_capability>
cmake --build build -j
export HDF5_PLUGIN_PATH="$PWD/build"
python3 b3d_cli.py -i input.tif -o compressed_lossless.h5 --dataset /image --chunk 16 256 256 --quant-step 0 # lossless
python3 b3d_cli.py -i input.tif -o compressed_lossy.h5 --dataset /image --chunk 16 256 256 --quant-step 10 # lossy
```

Replace the architecture placeholder with the GPU architecture supported by the installed CUDA toolkit, for example `75` for a compatible device. Adjust the chunk rank and dimensions to fit the input. The h5py HDF5 library must be ABI-compatible with the HDF5 library used to build the plugin. This has not been verified; use a matched environment and check the linked libraries if plugin loading fails. No GUI is needed.

The CLI copies a single nonempty 2-D or 3-D little-endian signed or unsigned 8-bit or 16-bit dataset and its dataset attributes to a new HDF5 file. It does not copy other datasets, groups' attributes, links, file attributes, or dataset creation properties. Compression is lossless with the upstream default filter settings. It will not overwrite an existing output; errors after output creation can leave an incomplete file. Filter availability does not prove GPU availability or correctness. CUDA device 0 is used by the upstream filter.

Before using real data, test both directions against the upstream example files and perform a full lossless round-trip comparison. In particular verify that compressed chunks actually use filter 32016 and that an independent HDF5 process can read them. The CLI checks chunk filter masks but has not been exercised against a real plugin in this environment. Preserve the originals. Source licenses remain in LICENSE and source, including CUDPP subdirectory licenses.


To use this plugin with Matlab's h5read, export the path to libB3D_HDF5_plugin.so as HDF5_PLUGIN_PATH,
export HDF5_PLUGIN_PATH=/home/user/folder_containing_libB3D_HDF5_plugin.so/
Then open Matlab. Confirm the correct path via getenv('HDF5_PLUGIN_PATH').
Then h5read('/home/user/h5_written_by_B3D.h5','/image') will work.
Note that there is bug where GPU pointers allocated are not correctly freed.
So Matlab's h5read may crash time to time. 

