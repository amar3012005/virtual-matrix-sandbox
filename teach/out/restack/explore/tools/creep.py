import re,sys
for b in open(sys.argv[1]).read().split('####')[1:]:
    a=[tuple(map(int,x)) for x in re.findall(r'chest ax (-?\d+) pa \d+ -> rack ax (-?\d+)',b)]; c=sorted(y-x for x,y in a); print(b[:60].strip()[-12:],'chest',sorted(x for x,_ in a),'\n   rack',sorted(y for _,y in a),'\n   creep',c,'median',c[len(c)//2])
