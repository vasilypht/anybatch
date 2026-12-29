"""A model that connects two others: find objects and read the text on each.

Each model is a server of its own; this one needs no GPU::

    anybatch serve yolo11n.pt --port 8001
    anybatch serve paddleocr --port 8002
    anybatch serve examples/read_objects.py --port 8000

    curl localhost:8000/v1/read-objects -F file=@photo.jpg

The addresses are options: ``--yolo http://yolo:8000 --ocr http://ocr:8000``.
"""

from typing import override

import anybatch as ab


class ReadObjects(ab.Model):
    """Reads the text on each object, or on the whole photo if there are none.

    Parameters
    ----------
    yolo : str
        Address of the server that finds objects.
    ocr : str
        Address of the server that reads text.
    """

    task = "read-objects"

    def __init__(self, yolo: str = "http://localhost:8001", ocr: str = "http://localhost:8002") -> None:
        self.find = ab.remote.detect(yolo)
        self.read = ab.remote.ocr(ocr)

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
        texts = await self.read.map(photo.crop(one.box) for one in objects)
        return {
            "objects": [{"label": one.label, "text": text.text} for one, text in zip(objects, texts, strict=True)],
            "text": "",
        }
