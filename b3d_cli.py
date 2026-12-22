"""Compress a TIFF image or stack into an HDF5 dataset using B3D."""
import argparse
from decimal import Decimal, InvalidOperation, ROUND_HALF_UP
import itertools
import os
from pathlib import Path
import sys
import tempfile
import zarr
import time
import glob
from tqdm import tqdm
import nd2
import dask.array as da
import tifffile
import numpy as np



FILTER_ID = 32016 # This is for B3D
# HDF5 reads this setting when its library is initialized, so set it
    # before importing h5py. Preserve any existing plugin directories.
script_dir = str(Path(__file__).resolve().parent)
existing_paths = os.environ.get('HDF5_PLUGIN_PATH')
os.environ['HDF5_PLUGIN_PATH'] = os.pathsep.join(path for path in (script_dir, existing_paths) if path)
print('HDF5_PLUGIN_PATH is : {}'.format(os.environ['HDF5_PLUGIN_PATH']))
import h5py


def positive_int(value):
    try:
        number = int(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError('chunk dimensions must be integers') from exc
    if number <= 0:
        raise argparse.ArgumentTypeError('chunk dimensions must be positive')
    return number


def scaled_parameter(value):
    """Encode a nonnegative decimal as a thousandths-scaled uint32."""
    try:
        number = Decimal(value)
        if not number.is_finite() or number < 0:
            raise ValueError
        scaled = (number * 1000).quantize(Decimal(1), rounding=ROUND_HALF_UP)
        if scaled > 0xffffffff or (number > 0 and scaled == 0):
            raise ValueError
        return int(scaled)
    except (InvalidOperation, ValueError):
        raise argparse.ArgumentTypeError(
            'must be nonnegative and representable in thousandths as uint32')


def uint32(value):
    try:
        number = int(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError('must be a nonnegative integer') from exc
    if not 0 <= number <= 0xffffffff:
        raise argparse.ArgumentTypeError('must fit in an unsigned 32-bit integer')
    return number

class TiffStack:

    def __init__(self, files):

        self.files = files
        try:
            first = tifffile.memmap(files[0])
        except:
            first=tifffile.imread(files[0])

        self.shape = (len(files), *first.shape)
        self.dtype = first.dtype
        self.ndim = 3
        self.size = np.prod(self.shape)

        del first

    def __len__(self):
        return len(self.files)

    def __getitem__(self, index):

        if not isinstance(index, tuple):
            index = (index,)

        index = index + (slice(None),) * (3 - len(index))

        z_idx, y_idx, x_idx = index

        indices = np.arange(len(self.files))[z_idx]

        def read_slice(i):
            try:
                img = tifffile.memmap(self.files[int(i)])
                return img[y_idx, x_idx]
            except ValueError:
                with tifffile.TiffFile(self.files[i]) as tif:
                    return tif.asarray()[y_idx, x_idx]

        if np.isscalar(indices):
            return read_slice(indices)

        return np.stack([read_slice(i) for i in indices])


class ND2Stack:

    def __init__(self, filename):
        self.file = nd2.ND2File(filename)
        self.image = self.file.to_dask()

        self.shape = self.image.shape
        self.dtype = self.image.dtype
        self.ndim = self.image.ndim
        self.size = self.image.size

    def __getitem__(self, index):
        return self.image[index].compute()

    def close(self):
        self.file.close()

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.close()

def main(argv=None):
    parser = argparse.ArgumentParser(description="Convert a 3D tif, Nikon ND2, or a folder with multiple tif files to B3D compressed HDF5 file. "
                                                 "It is assumed that libB3D_HDF5_plugin.so file is in the same directory as this script.")
    parser.add_argument('-i', required=True, help='Input 3D TIFF, 3D ND2, or a folder containing multiple 2D tifs. ND2 files '
                                                  'must be non-tiled, tiled ND2 files are not suppored.', dest='input')
    parser.add_argument('-o',  required=True, dest='output', help='Output compressed .h5 or .hdf5 file')
    parser.add_argument('--chunks', type=positive_int, nargs='+', required=True,
                        help='Chunk dimensions, e.g. 256 256 for 2D or 16 1024 1024 for 3D. Bigger chunk size uses more '
                             'GPU memory. E.g. a 128 1024 1024 chunk requirs about 5GB of GPU memory.')

    parser.add_argument('--dataset', default='/image', help='Output HDF5 dataset name (default: /image)',
                        required=False)
    parser.add_argument('--quant-step', type=scaled_parameter, default=0, metavar='Q',
                        help='Loss relative to noise; 0 means lossless (default: 0). Higher number is more quantization '
                             'resulting in lower size but higher difference from original. E.g. --quant-step 1 means compression '
                             'errors are 1\\sigma less than the noise, where \sigma is the input noise standard deviation '
                             'given in --read-noise. DO NOT use more than 3. ')
    parser.add_argument('--read-noise', type=scaled_parameter, default=0, metavar='E',
                        help='Camera read noise in electrons (default: 0). This is noise standard deviation. '
                             'A reasonable number is 1.6 as given in the paper.')

    parser.add_argument('--conversion', type=scaled_parameter, default=1, metavar='DN_PER_E',
                        help='camera conversion in DN/electron (default: 1). DN=digital number. It is a scaling factor of image. '
                             'A reasonable number is 2.1845 as given in the paper.')
    parser.add_argument('--background', type=uint32, default=0, metavar='DN',
                        help='camera background offset in integer DN (default: 0). DO NOT change unless absolutely certain.')
    parser.add_argument('--mode', type=int, choices=(1, 2), default=1,
                        help='B3D compression mode (default: 1). Mode 1 applies prediction and quantization together '
                             'after adjusting for the camera noise model. Mode 2 quantizes first, then applies prediction. '
                             'Mode 1 is suitable for smaller quantization step (<2), mode 2 suitable for higher quantization (>=3)')
    args = parser.parse_args(argv)
    if args.conversion == 0:
        parser.error('--conversion must round to a positive value')

    options = (args.quant_step, args.mode, args.conversion, args.background, args.read_noise)
    # From Github code,
    #dset2 = f2.create_dataset("B3D_Mode1_1.00", data=dset.value, chunks=chunks, compression=32016,
    #    compression_opts=(round(quantStep * 1000), compressionMode, round(conversion * 1000), bgLevel, round(readNoise * 1000)))

    if args.chunks is not None and len(args.chunks) not in (2, 3):
        parser.error('--chunks requires two or three dimensions')
    if Path(args.output).suffix.lower() not in ('.h5', '.hdf5'):
        parser.error('output filename must end in .h5 or .hdf5')
    if not args.dataset.startswith('/') or args.dataset == '/':
        parser.error('--dataset must be an absolute HDF5 dataset path starting with "/"')


    output = Path(args.output)


    if not output.parent.is_dir():
        raise ValueError(f'output directory does not exist: {output.parent}')
    if os.path.lexists(output):
        raise ValueError(f'output already exists: {output}')
    if not h5py.h5z.filter_avail(FILTER_ID):
        raise RuntimeError('B3D filter 32016 unavailable; set HDF5_PLUGIN_PATH before starting')
    info = h5py.h5z.get_filter_info(FILTER_ID)
    if not info & h5py.h5z.FILTER_CONFIG_ENCODE_ENABLED:
        raise RuntimeError('B3D filter does not support compression')

    if os.path.isfile(args.input):
        _, ext = os.path.splitext(args.input)
        if str(ext).lower() in ('.tif', '.tiff'):
            store = tifffile.imread(args.input, aszarr=True)
            image = zarr.open(store, mode='r')
        elif str(ext).lower()=='.nd2':
            image = ND2Stack(args.input)
        dim=image.shape
        dtype=image.dtype
    elif os.path.isdir(args.input):
        files = sorted(glob.glob(os.path.join(args.input, '*.tif')))
        image = TiffStack(files)
        dim = image.shape
        dtype = image.dtype

    else:
        raise ValueError('input must be a directory or file. You entered: {}'.format(args.input))

    print('Input image shape {}'.format(dim))
    print("Image dtype:", image.dtype)

    if image.ndim not in (2, 3) or any(n == 0 for n in image.shape):
        raise ValueError(f'TIFF must be a nonempty 2-D image or 3-D stack; got shape {image.shape}')

    if dtype.kind not in 'ui' or dtype.itemsize not in (1, 2):
        raise ValueError(f'TIFF pixels must be 8-bit or 16-bit integers; got {dtype}')

    # The original filter accepts little-endian integers only.

    chunk = tuple(args.chunks)
    if len(chunk) != len(dim) or any(c > n for c, n in zip(chunk, dim)):
        raise ValueError('chunk dimensions must match and fit within the image shape')



    t1=time.perf_counter()

    source = image

    with h5py.File(output, 'x') as destination:

        result = destination.create_dataset(args.dataset, shape=source.shape, dtype=source.dtype,
                                            chunks=chunk, compression=FILTER_ID, compression_opts=options)
        for start in tqdm(range(0, source.shape[0], chunk[0])):
            selection = ((slice(start, min(start + chunk[0], source.shape[0])),)
                         + (slice(None),) * (source.ndim - 1))
            result[selection] = source[selection]
        destination.flush()
        for offset in itertools.product(*(range(0, n, c) for n, c in zip(source.shape, chunk))):
            filter_mask, _ = result.id.read_direct_chunk(offset)
            if filter_mask & 1:
                raise RuntimeError(f'B3D was skipped for chunk {offset}')


    t2=time.perf_counter()-t1
    print(f'Wrote {output} ({args.dataset}) in {t2:.2f} seconds')
    try:
        image.close()
    except:
        pass

if __name__ == '__main__':
    sys.exit(main())
