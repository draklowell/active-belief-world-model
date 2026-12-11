from pathlib import Path

from PIL import Image, ImageOps

PADDING_FILL = "white"


def load_rgb_image(path: Path) -> Image.Image:
    """Read a screenshot from disk as an RGB image.

    Args:
        path: Screenshot file.

    Returns:
        Decoded RGB image detached from the file.
    """
    with Image.open(path) as image:
        return image.convert("RGB")


def resize_within(image: Image.Image, max_size: int | None) -> Image.Image:
    """Downscale an image so its longest side is at most `max_size`, preserving aspect ratio.

    This follows the `max_size` behavior of the stable-diffusion.cpp image client, including
    Lanczos resampling, and never upscales.

    Args:
        image: Source image.
        max_size: Longest-side cap, or None to keep the source size.

    Returns:
        Resized copy, or the source image when no resizing is needed.
    """
    if max_size is None or max(image.size) <= max_size:
        return image
    resized = image.copy()
    resized.thumbnail((max_size, max_size), Image.Resampling.LANCZOS)
    return resized


def pad_to_multiple(image: Image.Image, multiple: int) -> Image.Image:
    """Pad the right and bottom edges with white so both sides are multiples of `multiple`.

    This follows the `padding_multiple` behavior of the stable-diffusion.cpp image client and
    never crops or stretches screenshot content.

    Args:
        image: Source image.
        multiple: Positive alignment divisor.

    Returns:
        Padded image whose top-left region equals the source.
    """
    width, height = image.size
    padded_width = -(-width // multiple) * multiple
    padded_height = -(-height // multiple) * multiple
    return ImageOps.expand(
        image, border=(0, 0, padded_width - width, padded_height - height), fill=PADDING_FILL
    )


def prepare_edit_pair(
    current: Image.Image, target: Image.Image, max_size: int | None, padding_multiple: int
) -> tuple[Image.Image, Image.Image, tuple[int, int]]:
    """Apply identical geometry to a source screenshot and its edited target.

    Both images are downscaled to the same longest-side cap and padded to the same alignment,
    so pixel coordinates keep their meaning. Pairs of different sizes fail, because resizing
    either image would change GUI coordinates.

    Args:
        current: Current screenshot used as the editing condition.
        target: Expected next screenshot.
        max_size: Longest-side cap, or None to keep the source size.
        padding_multiple: Positive alignment divisor required by the model.

    Returns:
        Prepared current and target images, and the content width and height before padding.
    """
    if current.size != target.size:
        raise ValueError(
            f"Current and next screenshots differ in size: {current.size} and {target.size}."
        )
    current = resize_within(current, max_size)
    target = resize_within(target, max_size)
    return (
        pad_to_multiple(current, padding_multiple),
        pad_to_multiple(target, padding_multiple),
        current.size,
    )
