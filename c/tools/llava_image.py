"""A picture for the `joycaption` engine: what transformers' SiglipImageProcessor does before the tower, as RGB bytes.

The processor converts to RGB (through RGBA, composited onto white), squashes the picture to
384 x 384 with Lanczos whatever its aspect (no crop, no padding), and rescales to [-1, 1]. The engine does the last step
(so a picture travels as 442,368 bytes, not 1.7 MB of floats); this module does the first two with Pillow's own resampler,
which is the processor's resampler too. The EXIF orientation is not applied, as the processor does not. Needs Pillow."""
import io

SIZE = 384
PATCH = 14
GRID = SIZE // PATCH            # 27: the engine's IMAGE frame carries this grid
MAX_PIXELS = 64 << 20           # a header that claims more is a decompression bomb, refused unopened


def preprocess(data, size=SIZE):
    """Bytes of a picture file -> (RGB bytes [size][size][3], grid_h, grid_w). ValueError for what cannot be read."""
    try:
        from PIL import Image
    except ImportError as problem:
        raise ValueError(f"picture support needs Pillow ({problem})") from problem
    try:
        with Image.open(io.BytesIO(bytes(data))) as image:
            if image.width * image.height > MAX_PIXELS:
                raise ValueError(f"this picture is {image.width}x{image.height}: too large to open")
            image.load()
            if image.mode == "RGB":
                rgb = image
            else:      # the processor's convert_to_rgb: through RGBA, composited onto white (not PIL's alpha-dropping convert)
                rgba = image.convert("RGBA")
                white = Image.new("RGBA", rgba.size, "WHITE")
                white.paste(rgba, (0, 0), rgba)
                rgb = white.convert("RGB")
            if rgb.size != (size, size):
                rgb = rgb.resize((size, size), Image.LANCZOS)
            return rgb.tobytes(), size // PATCH, size // PATCH
    except ValueError:
        raise
    except Exception as problem:     # Pillow raises a dozen different types for a damaged or unsupported file
        raise ValueError(f"cannot read this picture ({problem})") from None
