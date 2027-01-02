"""Assemble three panels without drawing artificial lines across joins.
Tensors below are uint8, one-channel, white=255, before CLIP normalization.
"""
import numpy as np
from review25 import decide, need, peers


def paint(data, g, draw, micro=False):
    """draw(segment, width, height) is the original machine's fixed-scale rasterizer.
    No additional y-scaling, fitting, raw slope or distance function here.
    """
    v = np.asarray(data)
    need(v.ndim == 1 and np.isfinite(v).all(), 'drawing data')
    parts = np.full((len(g),240,240),255,np.uint8)
    for i,(l,a,b,r,c,d) in enumerate(g):
        need(0 <= l <= a <= c < d <= b <= r <= len(v), 'raster axes')
        for x,y,s,t in [(l,a,0,47), (c if micro else a,d if micro else b,49,191), (b,r,193,240)]:
            if y>x:
                patch = draw(v[x:y],t-s,240)
                need(patch.dtype==np.uint8 and patch.shape==(240,t-s), 'strip')
                parts[i,:,s:t] = patch
    return parts


def blank(panels):
    q = panels.copy()
    q[:,:,48:192] = 255
    return q


def images(panels, ids, hosts=(0,1,2)):
    """[host, content, H, W]. Slot numbers are relative to the selected donors."""
    need(len(ids)==9 and ids[0]==0 and len(set(ids))==9 and min(ids)>=0
         and max(ids)<len(panels) and len(set(hosts))==3 and 0 in hosts, 'panel indices')
    tiles = panels[ids]
    batch = np.repeat(tiles[list(hosts),None],9,axis=1)
    batch[:,:,:,48:192] = tiles[None,:,:,48:192]
    return batch


def transport(tiles, normalized_render_input, draw, encode, selector=peers):
    """encode(batch, region) returns a 2D array of feature rows in the given order."""
    if tiles is None:
        return 0, []
    trace = []
    for g,left,right in tiles:
        views = []
        full = paint(normalized_render_input,g,draw)
        ids = selector(g,encode(blank(full),'flanks'))
        for panels in [full,paint(normalized_render_input,g,draw,micro=True)]:
            batch = images(panels,ids).reshape(27,240,240)
            features = encode(batch,'core')
            need(features.ndim==2 and len(features)==27, 'batch')
            views.append(features.reshape(3,9,-1))
        level = decide(np.stack(views))
        trace.append((level,ids))
    need(len(trace)>0,'no tiles')
    return min(level for level,ids in trace), trace


def reversed_tiles(n, tiles):
    """Mirror the existing observation geometry, including micro support. Do not resample."""
    if tiles is None:
        return None
    return [(n-g[:,[3,2,1,0,5,4]],right,left) for g,left,right in tiles]


def check_parent(tiles, render_input, draw, encode):
    """Return two blinded decisions plus witnesses. Reflect the same fixed-scale data."""
    f,fw = transport(tiles,render_input,draw,encode)
    b,bw = transport(reversed_tiles(len(render_input),tiles),render_input[::-1],draw,encode)
    return f,b,fw,bw
