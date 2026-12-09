import os

import numpy as np
import torch

KINDS = {
    'bf16': (np.dtype('<u2'), 4),
    'int8': (np.dtype('i1'), 2),
    'int16': (np.dtype('<i2'), 4),
    'uint8': (np.dtype('u1'), 2),
}


def to_numpy(t, kind):
    t = t.detach().cpu().contiguous()
    if kind == 'bf16':
        return t.to(torch.bfloat16).view(torch.int16).numpy().view(np.uint16)
    if kind == 'int8':
        if t.min() < -128 or t.max() > 127:
            raise ValueError(f'value out of int8 range: [{int(t.min())}, {int(t.max())}]')
        return t.to(torch.int8).numpy()
    if kind == 'int16':
        return t.to(torch.int16).numpy()
    if kind == 'uint8':
        if t.min() < 0 or t.max() > 255:
            raise ValueError(f'value out of uint8 range: [{int(t.min())}, {int(t.max())}]')
        return t.to(torch.uint8).numpy()
    raise ValueError(f'unknown kind {kind!r}')


def write_tensor(folder, name, t, kind, write_hex=True):
    dtype, width = KINDS[kind]
    arr = to_numpy(t, kind).astype(dtype, copy=False)
    arr.tofile(os.path.join(folder, name + '.bin'))
    if write_hex:
        words = arr.reshape(-1).view(np.dtype('u' + str(dtype.itemsize)))
        with open(os.path.join(folder, name + '.hex'), 'w', newline='\n') as f:
            f.write('\n'.join(format(int(w), f'0{width}x') for w in words))
            f.write('\n')
    return {'file': name + '.bin', 'kind': kind, 'shape': list(arr.shape), 'bytes_per_element': dtype.itemsize}


def read_tensor(folder, entry):
    dtype, _ = KINDS[entry['kind']]
    arr = np.fromfile(os.path.join(folder, entry['file']), dtype=dtype).reshape(entry['shape'])
    if entry['kind'] == 'bf16':
        return torch.from_numpy(arr.view(np.int16).copy()).view(torch.bfloat16)
    return torch.from_numpy(arr.copy())


def read_hex(folder, entry):
    dtype, _ = KINDS[entry['kind']]
    path = os.path.join(folder, entry['file'][:-4] + '.hex')
    with open(path) as f:
        words = np.array([int(line, 16) for line in f if line.strip()], dtype=np.dtype('u' + str(dtype.itemsize)))
    return words.view(dtype).reshape(entry['shape'])
