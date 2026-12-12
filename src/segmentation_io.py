"""Préparation sRGB des photos destinées à la segmentation."""

import hashlib
import io

import numpy as np
from PIL import Image, ImageCms, ImageOps


def load_srgb_photo(path, max_side=512):
    if max_side < 1:
        raise ValueError('La taille maximale doit être positive.')
    with Image.open(path) as source:
        image = ImageOps.exif_transpose(source)
        profile = image.info.get('icc_profile')
        if 'A' in image.getbands() or 'transparency' in image.info:
            rgba = image.convert('RGBA')
            image = Image.alpha_composite(Image.new('RGBA', rgba.size, 'white'), rgba).convert('RGB')
        if profile:
            image = ImageCms.profileToProfile(image, ImageCms.ImageCmsProfile(io.BytesIO(profile)),
                                             ImageCms.createProfile('sRGB'), outputMode='RGB',
                                             renderingIntent=ImageCms.Intent.RELATIVE_COLORIMETRIC)
        else:
            image = image.convert('RGB')
        original = image.copy()
    prepared = original.copy()
    prepared.thumbnail((max_side, max_side), Image.Resampling.LANCZOS)
    return original, np.asarray(prepared, np.float32) / 255.0


def pixel_fingerprint(rgb):
    pixels = np.rint(np.asarray(rgb) * 255).astype(np.uint8)
    dimensions = 'x'.join(map(str, pixels.shape)).encode('ascii')
    return hashlib.sha256(dimensions + pixels.tobytes()).hexdigest()
