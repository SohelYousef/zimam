from pairs import p,video,extract,other,read
from score import score_pairs
# Approximate main visible plume at the indexed frame, on 300 x 169 contact sheet.
# Exclude the shots with captions through the plume. Do not count secondary vents as background.
anchors={30:(73,0,299,124),300:(2,0,264,144),390:(0,0,258,148),480:(0,21,247,150),
570:(0,20,270,158),840:(0,23,225,159),930:(64,47,216,143),1020:(105,58,226,134),
1110:(130,69,226,128),1200:(137,82,226,132),1290:(144,91,201,130),1380:(146,93,199,130),
1470:(139,97,186,131),1830:(132,110,154,130)}
labels={n:[[x/300,y/169,r/300,b/169]] for n,(x,y,r,b) in anchors.items()}
extract('WA8','test','steam',video('WA8',read(p/'media/WA8.json'),labels))
src=read(p/'evidence/G03.json')
old={int(k[-3:]):[[a/100 for a in v[j:j+4]] for j in range(1,len(v),4)] for k,v in other.items() if k.startswith('G03')}
extract('G03','test','steam',video('G03',src,old))
for k in ['G03','WA8']:score_pairs(k)
