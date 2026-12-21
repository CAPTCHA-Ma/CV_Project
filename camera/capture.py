"""Open a video source and read BGR frames (issue #6).

The acquisition resolution is part of the camera contract: ``undistort()``
raises on any frame whose size differs from ``configs/camera.yaml`` instead of
rescaling it, so the source has to be configured, and verified, here.

``read_frame()`` returns ``None`` when the source ends or drops a frame.  It
never raises: a finished video or a flaky USB connection is a normal runtime
condition, and the caller decides whether to stop or retry (see
``docs/interface.md`` ①).
"""

import cv2

DEFAULT_IMAGE_SIZE_WH = (1920, 1080)


class FrameSource:
    """A camera or video file locked to one acquisition resolution."""

    def __init__(self, source=0, image_size_wh=DEFAULT_IMAGE_SIZE_WH):
        width, height = (int(value) for value in image_size_wh)
        if width <= 0 or height <= 0:
            raise ValueError("image_size_wh must contain positive width and height")
        self.source = source
        self.image_size_wh = (width, height)
        self._capture = None

    def open(self):
        """Open the source and verify that it really produces the configured size."""
        if self._capture is not None:
            return self
        capture = cv2.VideoCapture(self.source)
        if not capture.isOpened():
            capture.release()
            raise ValueError(f"Cannot open video source: {self.source!r}")
        capture.set(cv2.CAP_PROP_FRAME_WIDTH, self.image_size_wh[0])
        capture.set(cv2.CAP_PROP_FRAME_HEIGHT, self.image_size_wh[1])
        actual = (
            int(capture.get(cv2.CAP_PROP_FRAME_WIDTH)),
            int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT)),
        )
        if actual != self.image_size_wh:
            capture.release()
            raise ValueError(
                f"Video source reports width/height {actual}, "
                f"expected {self.image_size_wh}; undistort() does not rescale frames"
            )
        self._capture = capture
        return self

    def read_frame(self):
        """Return the next BGR frame, or ``None`` when the source ended or failed."""
        if self._capture is None:
            return None
        success, frame = self._capture.read()
        if not success or frame is None:
            return None
        return frame

    def release(self):
        """Release the device. Safe to call more than once."""
        if self._capture is not None:
            self._capture.release()
            self._capture = None

    def __enter__(self):
        return self.open()

    def __exit__(self, *exc_info):
        self.release()
        return False
