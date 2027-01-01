import numpy as np
from PIL import Image, ImageDraw

from crop_grading.inference.mango_fruit import CROP_SIDE, NEUTRAL, isolate


def _photo(surface=(205, 203, 200), fruits=((90, 70, 310, 230),)):
    image = Image.new("RGB", (400, 300), surface)
    draw = ImageDraw.Draw(image)
    for box in fruits:
        draw.ellipse(box, fill=(150, 165, 50))
    return image


def _checked():
    """A mango on high-contrast patterned cloth."""
    image = Image.new("RGB", (400, 300), (230, 110, 120))
    draw = ImageDraw.Draw(image)
    for y in range(0, 300, 20):
        for x in range((y // 20 % 2) * 20, 400, 40):
            draw.rectangle((x, y, x + 19, y + 19), fill=(40, 60, 150))
    draw.ellipse((90, 70, 310, 230), fill=(150, 165, 50))
    return image


def test_isolates_one_fruit_and_keeps_its_blemish():
    photo = _photo()
    ImageDraw.Draw(photo).ellipse((180, 130, 220, 170), fill=(40, 30, 25))
    fruit = isolate(photo)
    assert fruit is not None and fruit.usable
    assert fruit.image.size == (CROP_SIDE, CROP_SIDE)
    pixels = np.asarray(fruit.image)
    assert (pixels[0, 0] == NEUTRAL).all()
    assert pixels[CROP_SIDE // 2, CROP_SIDE // 2].max() < 80


def test_accepts_one_fruit_on_an_even_surface_of_any_colour():
    for surface in ((40, 40, 45), (230, 110, 120), (190, 110, 40)):
        fruit = isolate(_photo(surface=surface))
        assert fruit is not None and fruit.usable


def test_refuses_piles_patterned_surfaces_and_blank_photos():
    pile = [(x, y, x + 110, y + 80) for y in range(-30, 300, 62) for x in range(-40, 400, 88)]
    for photo in (
        _photo(fruits=pile),
        _checked(),
        _photo(fruits=()),
        Image.new("RGB", (20, 20)),
    ):
        fruit = isolate(photo)
        assert fruit is None or not fruit.usable
