"""Y10 filters new reach proposals only, without modifying boxes or base alerts."""
import numpy as np
from .yamm_temporal import SIGNAL
from .yamm_y09 import Water09,Intermittent,short_metrics
from .yamm_stroke import describe_stroke

class SwimEvidence(Intermittent):
    def __init__(self):
        super().__init__()
        self.swimming_until=-1.

    def sample(self,t,frame,row,net):
        if frame.shape[1]<1400 or frame.shape[0]<700:
            return super().sample(t,frame,row,net)
        n=row['track_id']
        recent=net.recent.get(n)
        if t<=self.last_sample or t-self.last_sample>.4:
            self.swimming_until=-1.
        decision=super().sample(t,frame,row,net)
        if not decision or decision[0]!=SIGNAL or self.active:return decision
        if not self.sequence or self.sequence[-1][0]!=t:return decision
        descriptor=describe_stroke(self.sequence)
        burst=short_metrics(self.sequence,net)
        if descriptor is None or burst is None:return decision
        rhythm,appearance=net.stroke.score(descriptor)
        glare=float(np.mean(self.light))
        reach=burst[1]
        # Under severe local reflection a changing bright outline is ambiguous.
        # Require conflicting pose evidence before vetoing a new request.
        swimmer=(appearance>=.66 and (rhythm>=.19 or reach<.49))
        ambiguous=(glare>=.032 and appearance>=.335 and reach<=(.64 if glare>=.075 else .50))
        if swimmer or ambiguous:
            self.swimming_until=t+1.35
        elif reach>.68 or appearance<.25 or (glare<.025 and appearance<.5):
            self.swimming_until=-1.
        if self.swimming_until<t:return decision
        # The parent records a cooldown tentatively. Undo that change for
        # this track so a later clear signal can be reviewed immediately.
        if recent is None:net.recent.pop(n,None)
        else:net.recent[n]=recent
        return None

class Water10(Water09):
    evidence_type=SwimEvidence
    route='behavior_y10'
    def __init__(self,ctx,reach,fast,angles,burst,stroke):
        super().__init__(ctx,reach,fast,angles,burst)
        self.model.stroke=stroke
