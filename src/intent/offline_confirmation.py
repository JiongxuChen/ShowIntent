"""Retrospective speech-assisted start refinement; offline use only.

No labels, clip IDs, categories or scene priors enter this policy. A speech-
assisted proposal may extend a visual episode backwards only through continuous
same-target CANDIDATE frames. It cannot create an episode, extend its end, or
bridge two visual episodes. Future visual confirmation makes this noncausal.
"""
from copy import deepcopy


def confirm_offline_starts(visual, proposals, *, max_lead_ms=600, max_gap_ms=250):
    if max_lead_ms < 0 or max_gap_ms <= 0:
        raise ValueError('Invalid lead/gap bound')
    if len(visual) != len(proposals):
        raise ValueError('Visual and speech proposals must share a clock')
    times=[r['timestamp_ms'] for r in visual]
    if any(a >= b for a,b in zip(times,times[1:])) or times != [r['timestamp_ms'] for r in proposals]:
        raise ValueError('Expected identical strictly increasing timestamps')
    result=deepcopy(visual);extensions=[]
    for i, anchor in enumerate(visual):
        tid=anchor.get('target_id')
        if anchor['state']!='SHOWING' or tid is None:
            continue
        if i and visual[i-1]['state']=='SHOWING' and visual[i-1].get('target_id')==tid:
            continue
        start=i
        while start:
            j=start-1;v=visual[j];p=proposals[j]
            if (times[i]-times[j]>max_lead_ms or times[start]-times[j]>max_gap_ms
                or v['state']!='CANDIDATE' or v.get('target_id')!=tid
                or p['state']!='SHOWING' or p.get('target_id')!=tid):
                break
            start=j
        if start==i:
            continue
        # Do not fill the entire off interval between two visual episodes.
        if start and visual[start-1]['state']=='SHOWING':
            continue
        for j in range(start,i):
            result[j]=deepcopy(proposals[j])
            result[j]['reason_codes']=list(result[j].get('reason_codes',[]))+['OFFLINE_VISUAL_POSTCONFIRMED_START']
            result[j]['confirmed_at_ms']=times[i]
        extensions.append(dict(target_id=tid,start_ms=times[start],visual_start_ms=times[i],lead_ms=times[i]-times[start]))
    return result,dict(policy='offline_visual_postconfirmation',causal=False,max_lead_ms=max_lead_ms,
                       max_gap_ms=max_gap_ms,extensions=extensions,
                       rejected_proposal_frames=sum(p['state']=='SHOWING' and r['state']!='SHOWING'
                                                    for p,r in zip(proposals,result)))
