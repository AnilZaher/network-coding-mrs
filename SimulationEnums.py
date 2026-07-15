from enum import Enum

class Delay(Enum):
    IDEAL = 0
    GAUSSIAN = 1
    UDP = 2
    SRARQ = 3
    ACRLNC = 4
    
    