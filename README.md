# Experimental Linux command-line port for B3D compression library



## Linux Port with Cmake 

This is an **unverified Linux port in progress** of the B3D compression library
written by Bálint Balázs,
```
https://github.com/balintbalazs/B3D
```

Corresponding publication: http://www.biorxiv.org/content/early/2017/07/21/164624

Five files are modified by **ChatGPT**. 
```
B3D/source/src/B3D_cudaCompress/CPU/EncodeCPU.cpp
B3D/source/src/B3D_cudaCompress/CPU/GolombRiceCPU.cpp
B3D/source/src/B3D_cudaCompress/CPU/YCoCgCPU.cpp
B3D/source/src/B3D_HDF5_plugin/cudaCompressFunctions.cpp
B3D/source/src/B3D_HDF5_plugin/HDF5_plugin.cpp
```

Do not use for important data until you build and validate it against known files. 


This port has been tested with the following environment,

```
Conda 23.3.1
Python 3.10.9
HDF5 1.10.6, bundled with Anaconda (Anaconda/lib/libhdf5.so)
CUDA-11.8
cuDNN 8.9.7.29
GCC 11.5.0
cmake 4.5.1, bundled with Anaconda
h5py 3.7.0
```


Make sure the appropriate CUDA paths are added to LD_LIBRARY_PATH. E.g.,
```
/usr/local/CUDA-11.8/extras/CUPTI/lib64/
/usr/local/CUDA-11.8/nvvm/lib64
/usr/local/CUDA-11.8/lib64/stubs
/usr/local/CUDA-11.8/lib64
/usr/local/cuDNN-8.9.7.29_cuda11/lib
```

## Compilation

Compile using the following commands,

```
mkdir build
cd build/
cmake -DCMAKE_CXX_FLAGS="-Wno-cpp" ../
make -j4
```
After successful compilation, ```libB3D_HDF5_plugin.so``` will be created inside the build folder.
Add the folder containing ```libB3D_HDF5_plugin.so``` to ```HDF5_PLUGIN_PATH```.

```
export HDF5_PLUGIN_PATH=/home/user/B3D/build/
```
Then run ```b3d_cli.py``` to convert a 3D tif to B3D compressed HDF5, example commands:

```
python3 b3d_cli.py -i input.tif -o compressed_lossless.h5 --dataset /image --chunk 64 1024 1024 --quant-step 0 # lossless
python3 b3d_cli.py -i input.tif -o compressed_lossy.h5 --dataset /image --chunk 64 1024 1024 \
            --quant-step 1 --read-noise 1.6 --conversion 2.18 # lossy
```


Usage:
```
usage: b3d_cli.py [-h] -i INPUT -o OUTPUT --chunks CHUNKS [CHUNKS ...] [--dataset DATASET] [--quant-step Q] [--read-noise E] [--conversion DN_PER_E]
                  [--background DN] [--mode {1,2}]

Convert a 3D tif, Nikon ND2, or a folder with multiple tif files to B3D compressed HDF5 file. It is assumed that libB3D_HDF5_plugin.so file is in the same
directory as this script.

options:
  -h, --help            show this help message and exit
  -i INPUT              Input 3D TIFF, 3D ND2, or a folder containing multiple 2D tifs. ND2 files must be non-tiled, tiled ND2 files are not suppored.
  -o OUTPUT             Output compressed .h5 or .hdf5 file
  --chunks CHUNKS [CHUNKS ...]
                        Chunk dimensions, e.g. 256 256 for 2D or 16 1024 1024 for 3D. Bigger chunk size uses more GPU memory. E.g. a 128 1024 1024 chunk requirs
                        about 5GB of GPU memory.
  --dataset DATASET     Output HDF5 dataset name (default: /image)
  --quant-step Q        Loss relative to noise; 0 means lossless (default: 0). Higher number is more quantization resulting in lower size but higher difference
                        from original. E.g. --quant-step 1 means compression errors are 1\sigma less than the noise, where \sigma is the input noise standard
                        deviation given in --read-noise. DO NOT use more than 3.
  --read-noise E        Camera read noise in electrons (default: 0). This is noise standard deviation. A reasonable number is 1.6 as given in the paper.
  --conversion DN_PER_E
                        camera conversion in DN/electron (default: 1). DN=digital number. It is a scaling factor of image. A reasonable number is 2.1845 as given
                        in the paper.
  --background DN       camera background offset in integer DN (default: 0). DO NOT change unless absolutely certain.
  --mode {1,2}          B3D compression mode (default: 1). Mode 1 applies prediction and quantization together after adjusting for the camera noise model. Mode 2
                        quantizes first, then applies prediction. Mode 1 is suitable for smaller quantization step (<2), mode 2 suitable for higher quantization
                        (>=3)

```

## Matlab 

To use this plugin with Matlab's h5read, export the path to ```libB3D_HDF5_plugin.so``` as ```HDF5_PLUGIN_PATH```,
```
export HDF5_PLUGIN_PATH=/home/user/folder_containing_libB3D_HDF5_plugin.so/
matlab &
```
Confirm the correct path has been included in Matlab via ```getenv('HDF5_PLUGIN_PATH')```.
Then the following command ```x=h5read('/home/user/h5_written_by_B3D.h5','/image')``` will work.
This is tested with Matlab 2024b. Note that there is bug (or feature?) where allocated GPU pointers 
are not freed and kept for further use. So Matlab's h5read will hold the temporary file pointer
in GPU. It should not be freed externally (e.g. using gpuDevice command). Otherwise, Matlab 
will crash. It also crashes occasionally because of the allocated pointer, 
but I was not able to reproduce the crash systematically. Note that Matlab HDF5 convention is XYZ (WHD)
while Python HDF5 convention is ZYX (DHW).


## Fiji
Open Fiji after exporting the HDF5_PLUGIN_PATH
```
export HDF5_PLUGIN_PATH=/home/user/folder_containing_libB3D_HDF5_plugin.so/
Fiji &
```
Then use Fiji->File->Import HDF5 to open the compressed HDF5 file.


