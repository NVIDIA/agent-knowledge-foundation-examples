#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Names and shapes of the arrays in a NumPy .npz file, with the standard library only: no numpy, nothing unpickled.

A .npz is a zip of .npy members; each .npy starts with a magic string, a version and a header dict that holds the
shape. The checks need only names and shapes, so they read the headers and never the data.
"""
import ast
import struct
import zipfile


def arrays(path):
    """{name: shape} for each array in PATH; ValueError when PATH is not a readable .npz."""
    out = {}
    try:
        with zipfile.ZipFile(path) as z:
            for member in z.namelist():
                if not member.endswith('.npy'):
                    continue
                with z.open(member) as f:
                    head = f.read(10)
                    if head[:6] != b'\x93NUMPY':
                        raise ValueError(f'{member} is not a .npy array')
                    major = head[6]  # version 1 has a 2-byte header length, versions 2 and 3 a 4-byte one
                    length = struct.unpack('<H', head[8:10])[0] if major == 1 else struct.unpack('<I', head[8:10] + f.read(2))[0]
                    header = ast.literal_eval(f.read(length).decode('utf8' if major >= 3 else 'latin1'))
                out[member[:-len('.npy')]] = tuple(header['shape'])
    except (zipfile.BadZipFile, OSError, KeyError, TypeError, SyntaxError, struct.error, ValueError) as exc:
        raise ValueError(f'{path} is not a readable .npz: {exc}') from exc
    return out
