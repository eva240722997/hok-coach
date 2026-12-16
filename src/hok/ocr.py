"""Text recognition that runs on this Mac (Apple's Vision framework); nothing leaves the machine.

It is used to find things on a screen: the clock, the "vs" of the score, the hero names
on a loading screen. It is not the reader for HUD numbers. On small digits that sit next
to icons it drops characters (score and K/D/A came out wrong on most test frames), so
those go through `hok.hud.digits`.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np


@dataclass(frozen=True)
class Text:
    s: str
    conf: float
    x: int
    y: int
    w: int
    h: int

    @property
    def cx(self) -> float:
        return self.x + self.w / 2

    @property
    def cy(self) -> float:
        return self.y + self.h / 2


def read(img: np.ndarray, languages: tuple[str, ...] = ("en-US",), accurate: bool = True) -> list[Text]:
    """Every piece of text found in a BGR image, with its box in pixels."""
    try:
        import Vision
        from Foundation import NSData
    except ImportError as e:  # not macOS, or pyobjc missing
        raise RuntimeError("on-device text recognition needs macOS and pyobjc-framework-Vision") from e

    ok, buf = cv2.imencode(".png", img)
    if not ok:
        raise ValueError("could not encode the image")
    raw = buf.tobytes()
    handler = Vision.VNImageRequestHandler.alloc().initWithData_options_(NSData.dataWithBytes_length_(raw, len(raw)), None)
    req = Vision.VNRecognizeTextRequest.alloc().init()
    req.setRecognitionLevel_(0 if accurate else 1)
    req.setUsesLanguageCorrection_(False)  # game text is names and numbers, not prose
    req.setRecognitionLanguages_(list(languages))
    done, err = handler.performRequests_error_([req], None)
    if not done:
        raise RuntimeError(f"text recognition failed: {err}")
    h, w = img.shape[:2]
    out = []
    for obs in req.results() or []:
        best = obs.topCandidates_(1)[0]
        b = obs.boundingBox()  # fractions of the image, origin at the bottom left
        out.append(Text(str(best.string()), float(best.confidence()), round(b.origin.x * w), round((1 - b.origin.y - b.size.height) * h), round(b.size.width * w), round(b.size.height * h)))
    return out
