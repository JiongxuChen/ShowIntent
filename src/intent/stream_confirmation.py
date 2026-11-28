"""Deadline-bounded visual confirmation of speech proposals in a delay buffer.

Future *media* observations are usable only after their processing has finished
in wall time and before the current frame's configured playback deadline.
Already emitted decisions are immutable. No annotation or clip identity is used.
"""
from copy import deepcopy


class StreamStartConfirmation:
    def __init__(self,*,max_lead_ms=600,max_gap_ms=250):
        if max_lead_ms<0 or max_gap_ms<=0:raise ValueError('Invalid bounds')
        self.max_lead_ms=max_lead_ms;self.max_gap_ms=max_gap_ms
        self.history=[];self.last_output=-1
        self.stats=dict(early_frames=0,unconfirmed_proposal_frames=0)

    def observe(self,visual,ready_wall_ms):
        row=deepcopy(visual);ts=row['timestamp_ms']
        if ready_wall_ms<ts:raise ValueError('Observation cannot precede capture')
        if self.history and ts<=self.history[-1][0]['timestamp_ms']:raise ValueError('Nonmonotonic observations')
        # Engine state depends on every preceding observation, not just the
        # confirming packet. Its availability is the prefix maximum.
        ready=max(ready_wall_ms,self.history[-1][1] if self.history else ready_wall_ms)
        self.history.append((row,ready))

    def decide(self,visual,proposal,*,timestamp_ms,deadline_wall_ms):
        if timestamp_ms<=self.last_output:raise ValueError('Cannot rewrite an emitted frame')
        if deadline_wall_ms<timestamp_ms:raise ValueError('Invalid playback deadline')
        self.last_output=timestamp_ms
        # Retain past context for the no-merge check, plus buffered future data.
        cutoff=timestamp_ms-max(2000,self.max_lead_ms*2+self.max_gap_ms)
        while len(self.history)>1 and self.history[1][0]['timestamp_ms']<cutoff:self.history.pop(0)
        output=dict(visual,timestamp_ms=timestamp_ms)
        tid=visual.get('target_id')
        if visual['state']=='SHOWING':return output
        if visual['state']!='CANDIDATE' or tid is None:
            return output
        known=[(v,r) for v,r in self.history if r<=deadline_wall_ms and v['timestamp_ms']<=timestamp_ms+self.max_lead_ms]
        current=next((i for i in range(len(known)-1,-1,-1) if known[i][0]['timestamp_ms']<=timestamp_ms),None)
        anchor=None
        if current is not None and timestamp_ms-known[current][0]['timestamp_ms']<=self.max_gap_ms:
            for i in range(current,len(known)):
                v,ready=known[i]
                if v.get('target_id')!=tid or (i>current and v['timestamp_ms']-known[i-1][0]['timestamp_ms']>self.max_gap_ms):break
                if v['state']=='SHOWING':
                    if v['timestamp_ms']>timestamp_ms:anchor=(v,ready)
                    break
                if v['state']!='CANDIDATE':break
            # Do not erase the complete gap between two visual episodes.
            first=current
            while first and known[first-1][0]['state']=='CANDIDATE' and known[first-1][0].get('target_id')==tid:first-=1
            if first and known[first-1][0]['state']=='SHOWING':anchor=None
        proposed=proposal['state']=='SHOWING' and proposal.get('target_id')==tid
        # Every early frame requires current same-target language support;
        # a prior admission never authorizes a later frame on its own.
        if anchor and proposed:
            self.stats['early_frames']+=1
            output.update(state='SHOWING',reason_codes=list(visual.get('reason_codes',[]))+['BUFFERED_VISUAL_POSTCONFIRMED_START'],
                          confirmed_at_ms=anchor[0]['timestamp_ms'],confirmation_ready_wall_ms=anchor[1],decision_deadline_wall_ms=deadline_wall_ms)
        else:
            if proposed:self.stats['unconfirmed_proposal_frames']+=1
        return output
