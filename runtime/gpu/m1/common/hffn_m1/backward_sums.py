"""One scalar backward reduction generator with explicit ABI bindings.

Binding data owns traversal/address decoding, not a second reduction body.
The generated native programs must remain byte-identical to their
qualified predecessors; no helper is inserted into GPU execution.
"""
from pathlib import Path
import json

_BINDINGS = {'native_001': {'domain': ['q', 'qs', 'qt', '++q'], 'accumulator': 's', 'left': 'up[p]', 'right': 'gz[(__HFFN_ROW__)*N+n]', 'before': '{uint p=slot(route[q]);', 'after': '}'}, 'native_002': {'domain': ['n', 'base+lane', 'end', 'n+=32u'], 'accumulator': 's', 'left': 'gz[r*N+n]', 'right': 'x[i*N+n]', 'before': '', 'after': ''}, 'native_003': {'domain': ['q', 'off[i]', 'off[i+1u]', '++q'], 'accumulator': 's', 'left': 'up[p]', 'right': 'gz[(__HFFN_ROW__)*N+n]', 'before': '{uint p=slot(route[q]);', 'after': '}'}, 'native_004': {'domain': ['n', 'base+lane', 'end', 'n+=32u'], 'accumulator': 's', 'left': 'gz[r*N+n]', 'right': 'x[i*N+n]', 'before': '', 'after': ''}, 'native_005': {'domain': ['n', 'base+lane', 'end', 'n+=32u'], 'accumulator': 's', 'left': 'gy[o*N+n]', 'right': None, 'before': '', 'after': ''}, 'native_006': {'domain': ['q', 'qs', 'qt', '++q'], 'accumulator': 's', 'left': 'up[p]', 'right': 'gz[(__HFFN_ROW__)*N+n]', 'before': '{uint p=slot(route[q]);', 'after': '}'}, 'native_007': {'domain': ['n', 'base+lane', 'end', 'n+=32u'], 'accumulator': 's', 'left': 'gz[r*N+n]', 'right': 'x[i*N+n]', 'before': '', 'after': ''}, 'native_008': {'domain': ['n', 'base+lane', 'end', 'n+=32u'], 'accumulator': 's', 'left': 'gz[r*N+n]', 'right': 'x[i*N+n]', 'before': '', 'after': ''}, 'native_009': {'domain': ['n', 'lane', 'N', 'n+=32u'], 'accumulator': 'bs', 'left': 'gy[o*N+n]', 'right': None, 'before': '', 'after': ''}, 'native_010': {'domain': ['n', 'lane', 'N', 'n+=32u'], 'accumulator': 's', 'left': 'h[r*N+n]', 'right': 'gy[o*N+n]', 'before': '', 'after': ''}, 'native_011': {'domain': ['e', '0', 'D', '++e'], 'accumulator': 'gh', 'left': 'down[p]', 'right': 'gy[target[p]*N+n]', 'before': '{uint p=r*D+e;', 'after': '}'}, 'native_012': {'domain': ['q', 'off[i]', 'off[i+1u]', '++q'], 'accumulator': 's', 'left': 'up[p]', 'right': 'gz[(__HFFN_ROW__)*N+n]', 'before': '{uint p=slot(route[q]);', 'after': '}'}, 'native_013': {'domain': ['n', 'lane', 'N', 'n+=32u'], 'accumulator': 's', 'left': 'gz[r*N+n]', 'right': 'x[i*N+n]', 'before': '', 'after': ''}, 'native_014': {'domain': ['n', 'base+lane', 'end', 'n+=32u'], 'accumulator': 'bs', 'left': 'gy[o*N+n]', 'right': None, 'before': '', 'after': ''}, 'native_015': {'domain': ['n', 'base+lane', 'end', 'n+=32u'], 'accumulator': 's', 'left': 'h[r*N+n]', 'right': 'gy[o*N+n]', 'before': '', 'after': ''}, 'native_016': {'domain': ['e', '0', 'D', '++e'], 'accumulator': 'gh', 'left': 'down[p]', 'right': 'gy[target[p]*N+n]', 'before': '{uint p=r*D+e;', 'after': '}'}, 'native_017': {'domain': ['q', 'off[i]', 'off[i+1u]', '++q'], 'accumulator': 's', 'left': 'up[p]', 'right': 'gz[(__HFFN_ROW__)*N+n]', 'before': '{uint p=slot(route[q]);', 'after': '}'}, 'native_018': {'domain': ['n', 'base+lane', 'end', 'n+=32u'], 'accumulator': 's', 'left': 'gz[r*N+n]', 'right': 'x[i*N+n]', 'before': '', 'after': ''}, 'native_019': {'domain': ['tile', '0', 'OWNER_TILES', '++tile'], 'accumulator': 's', 'left': 'partial[gid*OWNER_TILES+tile]', 'right': None, 'before': '', 'after': ''}, 'native_020': {'domain': ['n', 'base', 'e', '++n'], 'accumulator': 's', 'left': 'h[r*N+n]', 'right': 'gy[o*N+n]', 'before': '', 'after': ''}, 'native_021': {'domain': ['n', 'base', 'e', '++n'], 'accumulator': 'b', 'left': 'gy[o*N+n]', 'right': None, 'before': '', 'after': ''}, 'native_022': {'domain': ['t', '0', 'TILES', '++t'], 'accumulator': 's', 'left': 'pg[gid*TILES+t]', 'right': None, 'before': '', 'after': ''}, 'native_023': {'domain': ['t', '0', 'TILES', '++t'], 'accumulator': 's', 'left': 'pb[gid*TILES+t]', 'right': None, 'before': '', 'after': ''}, 'native_024': {'domain': ['q', '0', 'D', '++q'], 'accumulator': 'gh', 'left': 'down[p]', 'right': 'gy[target[p]*N+n]', 'before': '{uint p=r*D+q;', 'after': '}'}, 'native_025': {'domain': ['t', '0', 'TILES', '++t'], 'accumulator': 's', 'left': 'pb[gid*TILES+t]', 'right': None, 'before': '', 'after': ''}, 'native_026': {'domain': ['n', 'base', 'e', '++n'], 'accumulator': 'w', 'left': 'gz[r*N+n]', 'right': 'x[i*N+n]', 'before': '', 'after': ''}, 'native_027': {'domain': ['q', 'off[i]', 'off[i+1u]', '++q'], 'accumulator': 's', 'left': 'up[pp]', 'right': 'gz[(pp/D)*N+n]', 'before': '{uint pp=slot(route[q]);', 'after': '}'}, 'native_028': {'domain': ['q', 'off[i]', 'off[i+1u]', '++q'], 'accumulator': 's', 'left': 'up[p]', 'right': 'gz[(__HFFN_ROW__)*N+n]', 'before': '{uint p=slot(route[q]);', 'after': '}'}, 'native_029': {'domain': ['j', '0', 'qn', '++j'], 'accumulator': 'ss[j]', 'left': 'gz[r*N+n]', 'right': 'xv', 'before': '{uint p=slot(route[q0+j]),r=__HFFN_BLOCK_ROW__;', 'after': '}'}, 'native_030': {'domain': ['q', 'qs', 'qt', '++q'], 'accumulator': 's', 'left': 'up[p]', 'right': 'gz[(__HFFN_ROW__)*N+n]', 'before': '{uint p=slot(route[q]);', 'after': '}'}, 'native_031': {'domain': ['n', 'base+lane', 'end', 'n+=32u'], 'accumulator': 's', 'left': 'gz[r*N+n]', 'right': 'x[i*N+n]', 'before': '', 'after': ''}}

def reduction_source(name):
    spec=_BINDINGS[name]
    v,first,last,advance=spec['domain']
    term=spec['left']+('*'+spec['right'] if spec['right'] is not None else '')
    math=spec['accumulator']+'+='+term+';'
    return f'for(uint {v}={first};{v}<{last};{advance})'+spec['before']+math+spec['after']

def emit_header(path):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True);lines=['#pragma once']
    for name in _BINDINGS:
        if not name.startswith('native_'):continue
        source=reduction_source(name);params=[];literal=json.dumps(source)
        for marker,var in [('__HFFN_ROW__','hidden_r'),('__HFFN_BLOCK_ROW__','block_hidden_r')]:
            if marker in source:
                params.append(var);literal=literal.replace(marker,'" + '+var+' + "')
        macro='HFFN_M1_REDUCE_'+name.upper()+('('+','.join(params)+')' if params else '')
        lines.append('#define '+macro+' '+literal)
    path.write_text('\n'.join(lines)+'\n')

if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('--emit-header',required=True)
    emit_header(p.parse_args().emit_header)
