"""Rewrite a best.poly/finalists.poly exported before 2026-12-02 into the form the new export
writes (src/driver/pipeline_cmd.cpp export_poly_text): per block, f negated when its leading
coefficient is negative, and the skew line moved to follow n. Comment lines stay in place."""
import sys
def block_out(lines):
    cs=[(int(l[1:l.index(':')]), j) for j,l in enumerate(lines) if l[:1]=='c' and ':' in l and l[1:l.index(':')].isdigit()]
    if cs:
        top=max(cs)[1]
        if lines[top].split(':',1)[1].strip().startswith('-'):
            for _,j in cs:
                key,v=lines[j].split(':',1); v=int(v.strip())
                lines[j]='%s: %d' % (key, -v)
    sk=[l for l in lines if l.startswith('skew:')]
    rest=[l for l in lines if not l.startswith('skew:')]
    if sk:
        i=next((j for j,l in enumerate(rest) if l.startswith('n:')), None)
        rest = rest[:i+1]+sk+rest[i+1:] if i is not None else sk+rest
    return rest
t=open(sys.argv[1]).read()
end='\n' if t.endswith('\n') else ''
blocks=t[:len(t)-len(end)].split('\n\n')
sys.stdout.write('\n\n'.join('\n'.join(block_out(b.split('\n'))) for b in blocks)+end)
