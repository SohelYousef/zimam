"""Short local alert cues. No system volume changes or continuous siren."""
from functools import lru_cache
import io
import math
import struct
import threading
import wave


def pattern(score):
    v = max(0., min(float(score), 1.))
    return (1 + int(v >= .45) + int(v >= .70) + int(v >= .88),
            .12 + .38*v, .31 - .21*v)


@lru_cache(maxsize=32)
def cue(percent):
    n, gain, gap = pattern(percent/100.)
    rate = 24000
    duration = .125
    signal = bytearray()
    for i in range(n):
        hz = (660., 830.61, 987.77, 1108.73)[i]
        for j in range(int(duration*rate)):
            t = j/rate
            phase = 2*math.pi*hz*t
            env = min(1.,t/.010) * (1.-t/duration)**1.55
            v = gain*env*(.76*math.sin(phase)+.19*math.sin(2*phase)+.05*math.sin(3*phase))
            signal.extend(struct.pack("<h",round(32767*v)))
        if i+1<n:
            signal.extend(bytes(2*int(gap*rate)))
    data = io.BytesIO()
    with wave.open(data,"wb") as w:
        w.setparams((1,2,rate,0,"NONE","not compressed"))
        w.writeframes(signal)
    return data.getvalue()


class Alarm:
    def __init__(self):
        self.guard = threading.Lock()

    def play(self, score):
        try:
            import winsound
        except ImportError:
            from PyQt5.QtWidgets import QApplication
            QApplication.beep()
            return
        if not self.guard.acquire(blocking=False):
            return
        def sound():
            try:
                winsound.PlaySound(cue(round(score*100)),winsound.SND_MEMORY|winsound.SND_NODEFAULT)
            except RuntimeError:
                pass  # The visual notification remains available with no audio device.
            finally:
                self.guard.release()
        threading.Thread(target=sound,daemon=True).start()
