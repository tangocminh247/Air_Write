"""Gesture state independent of camera and UI, for deterministic testing."""
import math


def finger_up(points, tip, width=960, height=540):
    def distance(a, b):
        return math.hypot((points[a].x-points[b].x)*width,
                          (points[a].y-points[b].y)*height)
    # A slightly larger margin avoids treating a loosely curled finger as open.
    return distance(tip, 0) > distance(tip-2, 0) * 1.25


def thumb_up(points, width=960, height=540):
    def distance(a, b):
        return math.hypot((points[a].x-points[b].x)*width,
                          (points[a].y-points[b].y)*height)
    # Compare the thumb tip/IP distance to the palm center. This works for
    # either hand and does not depend on whether the image is mirrored.
    return distance(4, 9) > distance(3, 9) * 1.20


def pose(points):
    up = [finger_up(points, tip) for tip in (8, 12, 16, 20)]
    writing = up[0] and not any(up[1:])
    fist = not any(up)
    five_fingers = all(up) and thumb_up(points)
    return writing, fist, five_fingers


class FinishGesture:
    """One event per fist; explicit open palm rearms, lost tracking does not."""
    def __init__(self, hold=0.5, grace=0.18, release_hold=0.20):
        self.hold = hold
        self.grace = grace
        self.release_hold = release_hold
        self.since = None
        self.missing_since = None
        self.release_since = None
        self.armed = True

    def update(self, fist, open_palm, now):
        if open_palm:
            if self.release_since is None:
                self.release_since = now
            elif now - self.release_since >= self.release_hold:
                self.armed = True
        else:
            self.release_since = None
        if not fist:
            # MediaPipe can miss a closed hand for one or two frames. Keep the
            # timer through a short dropout so a real 0.5 s hold still works.
            if self.since is not None:
                if self.missing_since is None:
                    self.missing_since = now
                elif now - self.missing_since > self.grace:
                    self.since = None
                    self.missing_since = None
            return False
        self.missing_since = None
        if not self.armed:
            return False
        if self.since is None:
            self.since = now
        if now - self.since >= self.hold:
            self.armed = False
            self.since = None
            return True
        return False
