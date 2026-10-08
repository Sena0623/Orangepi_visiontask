"""Image output shared by camera/view/tool code (no HTTP dependency)."""
import cv2


def encode_jpeg(frame, quality):
    """Return JPEG bytes, or None if OpenCV reports an encoding failure."""
    ok, buffer = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, quality])
    return buffer.tobytes() if ok else None
