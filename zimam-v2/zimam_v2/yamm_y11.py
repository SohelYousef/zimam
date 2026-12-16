"""Use Y10's review engine unchanged. Add per-track swimming cues and ID recovery."""
import numpy as np
from .yamm_y10 import Water10
from .yamm_y09 import short_metrics
from .yamm_stroke import describe_stroke
from .yamm_temporal import WATER,SIGNAL,STILL
from .yamm_recovery import Continuity

class Water11(Water10):
    route='behavior_y11'
    def __init__(self,ctx,reach,fast,angles,burst,stroke,recovery):
        super().__init__(ctx,reach,fast,angles,burst,stroke)
        self.continuity=Continuity(recovery)

    def step(self,t,proposals,frame,extra=(),boundary=()):
        rows,events=super().step(t,proposals,frame,extra,boundary)
        h,w=frame.shape[:2]
        obs={}
        for row in rows:
            n=row['track_id']
            box=tuple(row['box_xyxy'])
            if row['label'] not in (WATER,SIGNAL,STILL) or box not in self.base.current:continue
            v,quality=self.base.current[box]
            state=self.by_id.get(n)
            motion=None
            if (w>=1400 and h>=700 and state and state.sequence and
                state.sequence[-1][0]==t and row['label']==WATER):
                desc=describe_stroke(state.sequence)
                if desc is not None:
                    z=short_metrics(state.sequence,self.model)
                    if z is not None:
                        motion=(*self.model.stroke.score(desc),*z,float(np.mean(state.light)))
            if w>=1400 and h>=700:obs[n]=(box,v,quality,motion)
        return self.continuity.update(t,(w,h),rows,events,obs,self.base.tracks)
    def finish(self):
        events=super().finish()
        self.continuity.remap(events)
        self.continuity.reset()
        return events
