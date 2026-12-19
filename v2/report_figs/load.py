import json, numpy as np
R='/home/user/repo/'; F='/mnt/project-files/claude_outputs/final_1219/'
cat=json.load(open(R+'catalog.json')); train=json.load(open(R+'train_gold.json'))
va=set(json.load(open(R+'data304_outputs/split.json'))['val_query_ids'])
val=[q for q in train if q['query_id'] in va]
def ranks(cands, score, gold):
    o=np.argsort(-score,1,kind='stable'); oc=np.take_along_axis(cands,o,1)
    hit=(oc==gold[:,None]); return np.where(hit.any(1),hit.argmax(1),999)
