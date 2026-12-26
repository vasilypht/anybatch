"""A model that connects two others: find objects, cut them out, read their text.

Each model is a server of its own; this one needs no GPU::

    anybatch serve yolo11n.pt --port 8001
    anybatch serve paddleocr --port 8002
    anybatch serve examples/read_objects.py --port 8000

    curl localhost:8000/v1/read-objects -F file=@photo.jpg
"""

import math
import os
from typing import override

import numpy as np
from anybatch_client import Detection

import anybatch as ab


def cut(pixels: np.ndarray, objects: list[Detection]) -> list[np.ndarray]:
    """Cut objects out of a photo.

    Parameters
    ----------
    pixels : np.ndarray
        The photo.
    objects : list[Detection]
        What was found in it.

    Returns
    -------
    list[np.ndarray]
        An image for each object.
    """
    crops: list[np.ndarray] = []
    for found in objects:
        left, top, right, bottom = found.box
        # Outwards, so that even a tiny object has pixels.
        crops.append(pixels[int(top) : math.ceil(bottom), int(left) : math.ceil(right)])
    return crops


class ReadObjects(ab.Model):
    """Reads the text on each object, or on the whole photo if there are none."""

    task = "read-objects"
    find = ab.use(os.environ.get("YOLO_URL", "http://localhost:8001"), "detect")
    read = ab.use(os.environ.get("OCR_URL", "http://localhost:8002"), "ocr")

    @override
    async def run(self, photo: ab.ImageFile, params: ab.Params) -> object:
        """Read one photo.

        Parameters
        ----------
        photo : ab.ImageFile
            The photo.
        params : ab.Params
            There are none.

        Returns
        -------
        object
            Label and text of each object.
        """
        objects = (await self.find(photo)).detections
        if not objects:
            return {"objects": [], "text": (await self.read(photo)).text}
        texts = await self.read.map(await self.offload(cut, photo.pixels, objects))
        return {
            "objects": [{"label": one.label, "text": text.text} for one, text in zip(objects, texts, strict=True)],
            "text": "",
        }
