#!/usr/bin/env python3
"""
unify_2d3d.py  --  2D drawing JSON  +  3D B-Rep JSON  ->  unified semantic JSON

Usage:
    python3 unify_2d3d.py <drawing_2d.json> <brep_3d.json> [-o unified.json]

Pipeline (each step adds evidence; every link carries confidence + evidence list):
  1. Normalise 2D: sheet scale (title block), dimension semantics (type bits, %%c, THRU X n)
  2. Detect views by clustering drawing geometry (frame / title block removed)
  3. Register each view to 3D: axis map, mirror signs, translation (search, scored by evidence)
  4. Link 2D circles/arcs -> 3D hole / arc / fillet / round features
  5. Link 2D dimensions -> 3D features and 3D dimensions
  6. Attach GD&T, title-block data, run consistency checks, list what is unmatched
"""
import argparse, itertools, json, math, re
from collections import defaultdict

AX = "xyz"
TOL_MM = 0.3          # model-space tolerance for coordinate coincidence
TOL_VAL = 0.06        # tolerance for value equality (mm)


# ----------------------------------------------------------------------------- helpers
def close(a, b, t=TOL_VAL):
    return abs(a - b) <= t


def major_axis(v, thr=0.99):
    """index of the world axis a unit vector is parallel to, else None"""
    if not v:
        return None
    n = math.sqrt(sum(c * c for c in v)) or 1.0
    for i, c in enumerate(v):
        if abs(c) / n >= thr:
            return i
    return None


# ----------------------------------------------------------------------------- 1. normalise 2D
def parse_scale(texts):
    for t in texts:
        m = re.fullmatch(r"\s*(\d+(?:\.\d+)?)\s*:\s*(\d+(?:\.\d+)?)\s*", t.get("text") or "")
        if m:
            return float(m.group(1)) / float(m.group(2)), t["handle"]
    return 1.0, None


def norm_dimension(d, scale):
    a = d["attributes"]
    raw = d["text"] or "<>"
    base = d["dimension_type"] & 7          # DXF: 0/1 linear, 3 diameter, 4 radius
    is_dia_sym = "%%c" in raw
    qty = 1
    m = re.search(r"X\s*(\d+)", raw)
    if m:
        qty = int(m.group(1))
    sheet_val = d["measured_value"]
    out = {
        "dxf_handle": d["handle"],
        "text": raw.replace("%%c", "\u2300"),
        "kind": {0: "linear", 1: "aligned", 3: "diameter", 4: "radius"}.get(base, f"type{base}"),
        "diameter_symbol": is_dia_sym,
        "through": "THRU" in raw.upper(),
        "quantity": qty,
        "sheet_value": round(sheet_val, 4),
        "model_value": round(sheet_val / scale, 4),
        "defpoint": a.get("defpoint"),
        "p2": a.get("defpoint2"),
        "p3": a.get("defpoint3"),
        "p4": a.get("defpoint4"),
    }
    if out["p2"] and out["p3"]:
        # the export gives no dimension angle: the measured value equals the extension-point
        # separation along the measured axis, which tells us the orientation
        dx = abs(out["p2"]["x"] - out["p3"]["x"])
        dy = abs(out["p2"]["y"] - out["p3"]["y"])
        out["orientation"] = "h" if close(dx, sheet_val, 0.01) else "v" if close(dy, sheet_val, 0.01) else "oblique"
    return out


# ----------------------------------------------------------------------------- 2. views
def ent_bbox(e):
    a, t = e["attributes"], e["entity_type"]
    if t == "LINE":
        xs, ys = [a["start"]["x"], a["end"]["x"]], [a["start"]["y"], a["end"]["y"]]
    elif t in ("CIRCLE", "ARC"):
        c, r = a["center"], a["radius"]
        xs, ys = [c["x"] - r, c["x"] + r], [c["y"] - r, c["y"] + r]
    elif t == "ELLIPSE":
        xs, ys = [a["center"]["x"]], [a["center"]["y"]]
    else:
        return None        # LWPOLYLINE / SPLINE: export carries no vertices/control points
    return min(xs), min(ys), max(xs), max(ys)


def title_block_region(texts):
    keys = {"Title:", "Standard:", "Client:", "Scale:", "Material:", "Weight:", "Revision:", "Drawn:"}
    pts = [(t["attributes"]["insert"]["x"], t["attributes"]["insert"]["y"]) for t in texts if t["text"] in keys]
    if not pts:
        return None
    return (min(p[0] for p in pts) - 5, 0, 1e9, max(p[1] for p in pts) + 6)


def detect_views(entities, texts, margin=1.0):
    tb = title_block_region(texts)
    kept, skipped = [], defaultdict(int)
    for e in entities:
        bb = ent_bbox(e)
        if bb is None:
            skipped["no_coordinates(" + e["entity_type"] + ")"] += 1
            continue
        if e["attributes"].get("lineweight") in (70, 35):
            skipped["sheet_frame_or_zone_marks"] += 1
            continue
        cx, cy = (bb[0] + bb[2]) / 2, (bb[1] + bb[3]) / 2
        if tb and tb[0] <= cx <= tb[2] and tb[1] <= cy <= tb[3]:
            skipped["title_block"] += 1
            continue
        kept.append((e, bb))
    par = list(range(len(kept)))

    def find(i):
        while par[i] != i:
            par[i] = par[par[i]]
            i = par[i]
        return i

    for i in range(len(kept)):
        for j in range(i + 1, len(kept)):
            a, b = kept[i][1], kept[j][1]
            if a[0] - margin <= b[2] and b[0] - margin <= a[2] and a[1] - margin <= b[3] and b[1] - margin <= a[3]:
                par[find(i)] = find(j)
    groups = defaultdict(list)
    for i, k in enumerate(kept):
        groups[find(i)].append(k)
    views, frags = [], []
    for g in sorted(groups.values(), key=lambda g: (-min(k[1][1] for k in g), min(k[1][0] for k in g))):
        bb = (min(k[1][0] for k in g), min(k[1][1] for k in g), max(k[1][2] for k in g), max(k[1][3] for k in g))
        rec = {"entities": [k[0] for k in g], "bbox": bb}
        rec["has_ellipse"] = any(k[0]["entity_type"] == "ELLIPSE" for k in g)
        small = len(g) < 5 or (tb is not None and bb[3] <= tb[3])      # tiny cluster / projection symbol in title area
        (frags if small else views).append(rec)
    return views, frags, dict(skipped), tb


# ----------------------------------------------------------------------------- 3D index
class Model:
    def __init__(self, d):
        self.d = d
        self.faces = {f["id"]: f for f in d["faces"]}
        self.features = [f for f in d["features"] if f["source"] == "geometry"]
        self.gnn_groups = [f for f in d["features"] if f["source"] != "geometry"]
        self.dims = d["dimensions"]
        self.refs = self._build_refs()
        self.feat_of_face = defaultdict(list)
        for f in self.features:
            for fid in f["faces"]:
                self.feat_of_face[fid].append(f["id"])

    def fradius(self, f):
        if f["kind"] == "hole":
            return f["diameter"] / 2
        return f.get("radius")

    def _build_refs(self):
        """per world axis: list of (coordinate, ('face'|'feature', id, note)) a drawing line can sit on"""
        refs = {0: [], 1: [], 2: []}
        for f in self.d["faces"]:
            if f["type"] == "plane":
                k = major_axis(f["normal"], 0.999)
                if k is not None:
                    refs[k].append((f["offset"] * f["normal"][k], ("face", f["id"], "plane")))
            elif f["type"] == "cylinder" and f.get("axis_point"):
                ka = major_axis(f["axis_dir"])
                for k in range(3):
                    if k != ka:
                        for s in (-1, 1):
                            refs[k].append((f["axis_point"][k] + s * f["radius"], ("face", f["id"], "silhouette")))
                        refs[k].append((f["axis_point"][k], ("face", f["id"], "axis")))
        for ft in self.features:
            if ft.get("axis_point"):
                ka = major_axis(ft["axis_dir"])
                for k in range(3):
                    if k != ka:
                        refs[k].append((ft["axis_point"][k], ("feature", ft["id"], "axis")))
        return refs

    def refs_at(self, k, coord, tol=TOL_MM):
        return [r for c, r in self.refs[k] if abs(c - coord) <= tol]

    def dim_candidates(self, axis_idx, value):
        """3D dimensions measuring `value` along world axis `axis_idx`"""
        out = []
        for dm in self.dims:
            k = dm["kind"]
            if k in ("distance", "position") and dm.get("direction"):
                ax = major_axis(dm["direction"])
                if ax == axis_idx and close(dm["value"], value):
                    out.append((dm, "direct"))
            elif k == "size" and dm.get("axis") == AX[axis_idx] and close(dm["value"], value):
                out.append((dm, "direct"))
            elif k == "spacing" and dm.get("offset"):
                if close(abs(dm["offset"][axis_idx]), value):
                    out.append((dm, "offset_component"))
        return out


# ----------------------------------------------------------------------------- 3. registration
class View:
    def __init__(self, vid, rec):
        self.id, self.rec, self.bbox = vid, rec, rec["bbox"]
        self.circles = [e for e in rec["entities"] if e["entity_type"] in ("CIRCLE", "ARC")]
        self.vlines, self.hlines = [], []
        for e in rec["entities"]:
            if e["entity_type"] == "LINE":
                s_, e_ = e["attributes"]["start"], e["attributes"]["end"]
                if abs(s_["x"] - e_["x"]) < 1e-3 and abs(s_["y"] - e_["y"]) > 3:
                    self.vlines.append(s_["x"])
                elif abs(s_["y"] - e_["y"]) < 1e-3 and abs(s_["x"] - e_["x"]) > 3:
                    self.hlines.append(s_["y"])
        self.pictorial = rec.get("has_ellipse", False)
        self.reg = None       # filled by register_view

    def near(self, p, slack=0.0):
        x0, y0, x1, y1 = self.bbox
        dx = max(x0 - p["x"], 0, p["x"] - x1)
        dy = max(y0 - p["y"], 0, p["y"] - y1)
        return math.hypot(dx, dy) - slack


def to_model(reg, sx, sy):
    """sheet point -> model coords on the two view axes (u,v). Returns dict axis_index->value"""
    u = reg["su"] * (sx - reg["ox"]) / reg["scale"]
    v = reg["sv"] * (sy - reg["oy"]) / reg["scale"]
    return {reg["u"]: u, reg["v"]: v}


def score_registration(model, view, vdims, reg, prim_pairs):
    s_prim = 0
    matched = []
    for c in view.circles:
        a = c["attributes"]
        R = a["radius"] / reg["scale"]
        pos = to_model(reg, a["center"]["x"], a["center"]["y"])
        best = None
        for ft in model.features:
            fr = model.fradius(ft)
            if fr is None or not close(fr, R, 0.1) or not ft.get("axis_point"):
                continue
            if major_axis(ft["axis_dir"]) != reg["n"]:
                continue
            res = max(abs(ft["axis_point"][k] - pos[k]) for k in (reg["u"], reg["v"]))
            if res <= TOL_MM and (best is None or res < best[0]):
                best = (res, ft["id"])
        if best:
            s_prim += 1
            matched.append((c["handle"], best[1], best[0]))
    s_sup = s_val = 0
    for d in vdims:
        if d["kind"] not in ("linear", "aligned") or d.get("orientation") not in ("h", "v"):
            continue
        k = reg["u"] if d["orientation"] == "h" else reg["v"]
        if model.dim_candidates(k, d["model_value"]):
            s_val += 1
        pa, pb = to_model(reg, d["p2"]["x"], d["p2"]["y"]), to_model(reg, d["p3"]["x"], d["p3"]["y"])
        if model.refs_at(k, pa[k]) and model.refs_at(k, pb[k]):
            s_sup += 1
    # silhouette check: the projected part bounding box should sit on lines of the view
    bmin, bmax = model.d["part"]["bbox_min"], model.d["part"]["bbox_max"]
    xs = sorted(reg["ox"] + reg["su"] * c * reg["scale"] for c in (bmin[reg["u"]], bmax[reg["u"]]))
    ys = sorted(reg["oy"] + reg["sv"] * c * reg["scale"] for c in (bmin[reg["v"]], bmax[reg["v"]]))
    s_box = sum(any(abs(x - l) <= 0.3 for l in view.vlines) for x in xs) + \
            sum(any(abs(y - l) <= 0.3 for l in view.hlines) for y in ys)
    return 3 * s_prim + 2 * s_sup + s_val + 2 * s_box, s_prim, s_sup, s_val, matched, s_box


def register_view(model, view, vdims, scale):
    best, runner = None, None
    for u, v in itertools.permutations(range(3), 2):
        n = ({0, 1, 2} - {u, v}).pop()
        # anchor candidates (primitive <-> feature with a valid axis point on this view)
        anchors = []
        for c in view.circles:
            a = c["attributes"]
            R = a["radius"] / scale
            for ft in model.features:
                fr = model.fradius(ft)
                if fr is None or not close(fr, R, 0.1) or not ft.get("axis_point") or major_axis(ft["axis_dir"]) != n:
                    continue
                anchors.append((a["center"]["x"], a["center"]["y"], ft["axis_point"][u], ft["axis_point"][v]))
        if not anchors:
            anchors = [None]
        for su, sv in itertools.product((1, -1), repeat=2):
            seen = set()
            for an in anchors:
                if an is None:
                    ox, oy = view.bbox[0], view.bbox[1]
                else:
                    ox, oy = an[0] - su * an[2] * scale, an[1] - sv * an[3] * scale
                key = (round(ox, 2), round(oy, 2))
                if key in seen:
                    continue
                seen.add(key)
                reg = dict(u=u, v=v, n=n, su=su, sv=sv, ox=ox, oy=oy, scale=scale, anchored=an is not None)
                sc = score_registration(model, view, vdims, reg, None)
                cand = (sc[0], sc[1], reg, sc)
                if best is None or cand[0] > best[0]:
                    runner, best = best, cand
                elif runner is None or cand[0] > runner[0]:
                    if not (cand[2]["u"], cand[2]["v"], cand[2]["su"], cand[2]["sv"]) == (best[2]["u"], best[2]["v"], best[2]["su"], best[2]["sv"]):
                        runner = cand
    return best, runner


# ----------------------------------------------------------------------------- 5. dimension linking
def link_dimension(model, d, view):
    """return list of link dicts for one normalised 2D dimension"""
    reg = view.reg if view and view.reg and view.reg["score"] > 0 else None
    links = []
    val = d["model_value"]

    # ---- round dimensions: diameter / radius / "%%c" linear
    if d["kind"] in ("diameter", "radius") or d["diameter_symbol"]:
        R = val / 2 if (d["kind"] == "diameter" or d["diameter_symbol"]) else val
        cands = [ft for ft in model.features if model.fradius(ft) and close(model.fradius(ft), R, 0.1)
                 and not (d["kind"] == "radius" and ft["kind"] == "hole")]
        sup_faces = set()
        if reg and d["p2"] and d["p3"]:                                 # linear %%c: ext points = silhouette
            for p in (d["p2"], d["p3"]):
                m = to_model(reg, p["x"], p["y"])
                k = reg["u"] if d["orientation"] == "h" else reg["v"]
                for r in model.refs_at(k, m[k]):
                    if r[0] == "face" and r[2] == "silhouette":
                        sup_faces.add(r[1])
        center = None
        if reg and d["kind"] == "radius" and d["defpoint"]:           # DXF radius dim: defpoint = centre
            center = to_model(reg, d["defpoint"]["x"], d["defpoint"]["y"])
        elif reg and d["kind"] == "diameter" and d["defpoint"] and d["p4"]:   # diameter: defpoint/defpoint4 opposite on circle
            center = to_model(reg, (d["defpoint"]["x"] + d["p4"]["x"]) / 2, (d["defpoint"]["y"] + d["p4"]["y"]) / 2)
        elif reg and d["p2"] and d["p3"]:                             # linear %%c: midpoint of the two silhouette points
            center = to_model(reg, (d["p2"]["x"] + d["p3"]["x"]) / 2, (d["p2"]["y"] + d["p3"]["y"]) / 2)
        scored = []
        for ft in cands:
            ev, sc = ["value_match"], 0.35
            if set(ft["faces"]) & sup_faces:
                ev.append("silhouette_on_feature_face"); sc += 0.4
            if center and ft.get("axis_point") and major_axis(ft["axis_dir"]) == reg["n"]:
                c = [ft["axis_point"][reg["u"]], ft["axis_point"][reg["v"]]]
                if math.hypot(center[reg["u"]] - c[0], center[reg["v"]] - c[1]) <= TOL_MM:
                    ev.append("dimension_centre_on_projected_feature_axis"); sc += 0.45
            if d["kind"] == "diameter" and ft["kind"] == "hole":
                ev.append("kind_match(diameter->hole)"); sc += 0.1
            if d["through"] and ft.get("through"):
                ev.append("THRU_matches_through_hole"); sc += 0.1
            scored.append((sc, ft, ev))
        scored.sort(key=lambda x: -x[0])
        if scored:
            top = scored[0][0]
            group = [s for s in scored if abs(s[0] - top) < 1e-9]
            if d["quantity"] > 1 and len(scored) >= d["quantity"]:
                # "THRU X n": link the whole repeated group when its size equals n
                same = [s for s in scored if s[1]["kind"] == scored[0][1]["kind"]]
                if len(same) == d["quantity"]:
                    group = same
                    for s in group:
                        s[2].append(f"quantity_{d['quantity']}_matches_{len(same)}_features")
                    top = min(1.0, top + 0.1)
            conf = round(min(0.99, top) / (1 if len(group) == 1 or d["quantity"] > 1 else 1.0), 2)
            if len(group) > 1 and d["quantity"] == 1:
                conf = round(conf * 0.6, 2)        # genuinely ambiguous: several equal candidates
            links.append({"to": {"src": "3d", "type": "feature", "ids": [g[1]["id"] for g in group]},
                          "relation": "dimensions", "confidence": conf,
                          "ambiguous": len(group) > 1 and d["quantity"] == 1,
                          "evidence": sorted({e for g in group for e in g[2]})})
        return links

    # ---- linear dimension
    if d.get("orientation") in ("h", "v") and reg:
        k = reg["u"] if d["orientation"] == "h" else reg["v"]
        pa, pb = to_model(reg, d["p2"]["x"], d["p2"]["y"]), to_model(reg, d["p3"]["x"], d["p3"]["y"])
        ra, rb = model.refs_at(k, pa[k]), model.refs_at(k, pb[k])
        faces_a = {r[1] for r in ra if r[0] == "face"}
        faces_b = {r[1] for r in rb if r[0] == "face"}
        feats = {r[1] for r in ra + rb if r[0] == "feature"}
        cands = model.dim_candidates(k, val)
        scored = []
        for dm, how in cands:
            ev, sc = [f"value_match_along_{AX[k]}"], 0.35
            if how == "offset_component":
                ev.append("component_of_axis_spacing")
            f_overlap = set(dm.get("faces", [])) & (faces_a | faces_b)
            if ra and rb:
                ev.append("both_extension_points_on_model_geometry"); sc += 0.25
            if f_overlap:
                ev.append(f"faces_in_common:{sorted(f_overlap)}"); sc += 0.2 + 0.1 * min(len(f_overlap), 2)
            if dm.get("feature") in feats or set(dm.get("features", [])) & feats:
                ev.append("feature_axis_on_extension_point"); sc += 0.15
            scored.append((sc, dm, ev))
        scored.sort(key=lambda x: -x[0])
        if scored:
            top = scored[0][0]
            tier = [s for s in scored if s[0] >= top - 1e-9]
            distinct = {(tuple(sorted(t[1].get("faces", []))), t[1].get("feature"), round(t[1]["value"], 3)) for t in tier}
            amb = len(distinct) > 1
            conf = round(min(top, 0.95) * (0.7 if amb else 1), 2)
            links.append({"to": {"src": "3d", "type": "dimension", "ids": [t[1]["id"] for t in tier[:6]]},
                          "relation": "dimensions", "confidence": conf, "ambiguous": amb,
                          "alternatives_count": len(scored) - len(tier),
                          "evidence": sorted({e for t in tier for e in t[2]})[:8],
                          "supporting_faces": sorted(faces_a | faces_b)[:8]})
    return links


# ----------------------------------------------------------------------------- GD&T / title block
def parse_gdt(g):
    c = g["attributes"].get("content", "")
    sym = re.search(r"\\Fgdt;(\w)", c)
    names = {"j": "position", "a": "angularity", "b": "perpendicularity", "c": "concentricity",
             "e": "flatness", "f": "parallelism", "g": "cylindricity", "i": "circularity", "r": "profile_of_a_surface"}
    tol = re.search(r"%%v([\d.]+)", c)
    dat = re.findall(r"%%v([A-Z])%%v", c)
    return {"symbol_code": sym.group(1) if sym else None,
            "characteristic": names.get(sym.group(1)) if sym else None,
            "tolerance_mm": float(tol.group(1)) if tol else None, "datums": dat, "raw": c}


def title_block(texts, scale_handle):
    by = {t["handle"]: t for t in texts}
    pos = [(t["text"], t["attributes"]["insert"]["x"], t["attributes"]["insert"]["y"]) for t in texts]
    labels = {l: (x, y) for l, x, y in pos if l.endswith(":")}
    out = {}
    for lab, key in [("Material:", "material"), ("Weight:", "weight"), ("Scale:", "scale"), ("Title:", "title"),
                     ("Standard:", "standard"), ("General Tolerances:", "general_tolerances"), ("Finish:", "finish")]:
        if lab not in labels:
            continue
        lx, ly = labels[lab]
        best = None
        for t, x, y in pos:
            if t.endswith(":") or t in ("of",) or t == lab:
                continue
            # value sits on (or just above) the label's row; label stays left or beside the value
            if abs(y - ly) < 8 and x > lx - 3 and (x - lx) < 70:
                dd = abs(y - ly) * 3 + abs(x - lx)
                if best is None or dd < best[0]:
                    best = (dd, t)
        if best:
            out[key] = best[1]
    return out


# ----------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("drawing")
    ap.add_argument("brep")
    ap.add_argument("-o", "--out", default="unified_wall_bracket.json")
    a = ap.parse_args()
    d2, d3 = json.load(open(a.drawing)), json.load(open(a.brep))
    model = Model(d3)

    # 1 normalise ---------------------------------------------------------------
    scale, scale_handle = parse_scale(d2["texts"])
    dims = [norm_dimension(x, scale) for x in d2["dimensions"]]
    tb = title_block(d2["texts"], scale_handle)

    # scale sanity: pick the scale (title-block / 1:1) that explains more dimensions
    def explained(s):
        n = 0
        for x in dims:
            v = x["sheet_value"] / s
            ok = any(close(dm["value"], v) or close(dm["value"], v / 2) or close(dm["value"], v * 2)
                     for dm in model.dims) or any(model.fradius(f) and (close(model.fradius(f), v) or close(2 * model.fradius(f), v)) for f in model.features)
            n += ok
        return n
    cand_scales = sorted({scale, 1.0})
    sc_scores = {s: explained(s) for s in cand_scales}
    best_scale = max(cand_scales, key=lambda s: (sc_scores[s], s == scale))
    if best_scale != scale:
        scale = best_scale
        dims = [norm_dimension(x, scale) for x in d2["dimensions"]]

    # 2 views -------------------------------------------------------------------
    vrecs, frags, skipped, tbr = detect_views(d2["drawing_entities"], d2["texts"])
    views = [View(f"V{i+1}", r) for i, r in enumerate(vrecs)]

    # dimension -> view by proximity of its feature points
    for dm in dims:
        p = dm["p2"] or dm["defpoint"]
        dm["_view"] = min(views, key=lambda v: v.near(p)) if views else None

    # 3 register ------------------------------------------------------------------
    for v in views:
        vd = [dm for dm in dims if dm["_view"] is v]
        best, runner = register_view(model, v, vd, scale)
        sc, nprim, nsup, nval = best[3][:4]
        if v.pictorial:                       # isometric/pictorial view: orthographic registration does not apply
            sc = 0
        reg = dict(best[2]); reg["score"] = sc
        reg["runner_up_score"] = runner[0] if runner else None
        v.reg = reg
        v.reg_detail = dict(primitive_matches=nprim, supported_linear_dims=nsup, value_matched_linear_dims=nval,
                            bbox_edges_on_view_lines=best[3][5], matched=best[3][4])
        v.vdims = vd

    # 4 geometry -> feature links ----------------------------------------------------
    feat_drawing = defaultdict(lambda: {"entity_handles": [], "views": set()})
    for v in views:
        for h, fid, res in v.reg_detail["matched"]:
            feat_drawing[fid]["entity_handles"].append(h)
            feat_drawing[fid]["views"].add(v.id)

    # 5 dimension links -----------------------------------------------------------------
    dim_links, unmatched_dims = [], []
    feat_dims = defaultdict(list)
    for dm in dims:
        v = dm["_view"]
        ls = link_dimension(model, dm, v)
        if not ls:
            unmatched_dims.append({"dxf_handle": dm["dxf_handle"], "text": dm["text"], "model_value": dm["model_value"],
                                   "view": v.id if v else None,
                                   "reason": "no 3D dimension/feature with this value along the view axis"
                                   if dm["kind"] in ("linear", "aligned") else "no feature with this radius"})
        for l in ls:
            rec = {"from": {"src": "2d", "type": "dimension", "id": dm["dxf_handle"], "text": dm["text"],
                            "model_value": dm["model_value"], "view": v.id if v else None}, **l}
            dim_links.append(rec)
            if l["to"]["type"] == "feature":
                for fid in l["to"]["ids"]:
                    feat_dims[fid].append(dm["dxf_handle"])
            else:  # via the 3D dimension's own feature reference
                for did in l["to"]["ids"][:1]:
                    fe = next((x for x in model.dims if x["id"] == did), {}).get("feature")
                    if fe is not None and not l["ambiguous"]:
                        feat_dims[fe].append(dm["dxf_handle"])

    # 6 annotations -----------------------------------------------------------------------
    annotations = []
    for g in d2["gdt_annotations"]:
        info = parse_gdt(g)
        p = g["attributes"]["insert"]
        v = min(views, key=lambda x: x.near(p)) if views else None
        near_d = [dm for dm in dims if dm["_view"] is v and dm["kind"] == "diameter"]
        target, conf = None, 0.0
        if near_d:
            dm = min(near_d, key=lambda x: math.hypot((x["defpoint"] or p)["x"] - p["x"], (x["defpoint"] or p)["y"] - p["y"]))
            ls = [l for l in dim_links if l["from"]["id"] == dm["dxf_handle"]]
            if ls:
                target, conf = ls[0]["to"], 0.4
        annotations.append({"dxf_handle": g["handle"], "type": "gdt", **info, "view": v.id if v else None,
                            "applies_to": target, "confidence": conf,
                            "note": "frame has no leader in the export; target = nearest diameter dimension in the nearest view - review"})

    # checks ---------------------------------------------------------------------------------
    checks = []
    w = re.search(r"([\d.]+)\s*g", tb.get("weight", ""))
    if w:
        rho = float(w.group(1)) / (d3["part"]["volume"] / 1000.0)
        checks.append({"check": "drawing_weight_vs_3d_volume", "weight_g": float(w.group(1)),
                       "volume_mm3": d3["part"]["volume"], "implied_density_g_cm3": round(rho, 3),
                       "plausible_for": "stainless steel (7.5-8.1 g/cm3)" if 7.5 <= rho <= 8.1 else "check material/units"})
    checks.append({"check": "sheet_scale", "title_block": tb.get("scale"), "used": scale,
                   "dimension_values_explained": {str(k): v for k, v in sc_scores.items()},
                   "note": "dimension values in the 2D export are measured on the sheet; model value = sheet / scale"})

    # assemble unified features --------------------------------------------------------------
    face_cls = {f["id"]: f["gnn"]["class"] for f in d3["faces"]}
    uni_features = []
    for ft in model.features:
        classes = sorted({face_cls[i] for i in ft["faces"]})
        dr = feat_drawing.get(ft["id"])
        dl = sorted(set(feat_dims.get(ft["id"], [])))
        uni_features.append({
            "id": f"F{ft['id']}", "kind": ft["kind"], "subtype": ft.get("subtype"),
            "diameter": ft.get("diameter"), "radius": ft.get("radius"), "through": ft.get("through"),
            "axis_dir": ft.get("axis_dir"), "axis_point": ft.get("axis_point"),
            "brep": {"feature_id": ft["id"], "face_ids": ft["faces"],
                     "step_ids": [model.faces[i]["step_id"] for i in ft["faces"]], "gnn_classes_of_faces": classes},
            "drawing": {"entity_handles": dr["entity_handles"] if dr else [], "views": sorted(dr["views"]) if dr else [],
                        "dimension_handles": dl},
            "status": "linked_geometry_and_dimension" if dr and dl else "linked_geometry_only" if dr else
                      "linked_dimension_only" if dl else "no_drawing_evidence"})

    stats = {
        "views_detected": len(views),
        "2d_dimensions": len(dims), "2d_dimensions_linked": len({l["from"]["id"] for l in dim_links}),
        "2d_dimensions_linked_confident(>=0.7)": len({l["from"]["id"] for l in dim_links if l["confidence"] >= 0.7}),
        "3d_features": len(uni_features),
        "3d_features_with_drawing_evidence": sum(f["status"] != "no_drawing_evidence" for f in uni_features),
    }

    unified = {
        "schema": "unified_2d3d/v1",
        "part": {"name": tb.get("title"), "units": "mm", "material": tb.get("material"),
                 "bbox_min": d3["part"]["bbox_min"], "bbox_max": d3["part"]["bbox_max"], "size": d3["part"]["size"],
                 "volume_mm3": d3["part"]["volume"], "title_block": tb},
        "sources": {"drawing": {"file": d2["file_name"], "sheet_scale": scale},
                    "brep": {"file": d3["source"]["file"], "sha256": d3["source"]["sha256"]}},
        "views": [{
            "id": v.id, "name_hint": ("pictorial (not registered)" if v.pictorial or v.reg["score"] == 0 else
                                      {"z": "top/bottom", "y": "front/back", "x": "left/right side"}[AX[v.reg["n"]]]),
            "sheet_bbox": [round(x, 3) for x in v.bbox], "entity_count": len(v.rec["entities"]),
            "entity_handles": [e["handle"] for e in v.rec["entities"]],
            "projection": {"sheet_x_axis": f"{'+' if v.reg['su']>0 else '-'}{AX[v.reg['u']]}",
                           "sheet_y_axis": f"{'+' if v.reg['sv']>0 else '-'}{AX[v.reg['v']]}",
                           "view_normal_axis": AX[v.reg["n"]],
                           "sheet_origin_of_model_origin": [round(v.reg["ox"], 3), round(v.reg["oy"], 3)],
                           "scale": v.reg["scale"]},
            "registration": {"score": v.reg["score"], "runner_up_score": v.reg["runner_up_score"],
                             "mirror_or_alt_ambiguous": v.reg["runner_up_score"] is not None and v.reg["runner_up_score"] >= v.reg["score"] > 0,
                             "anchored_on_geometry": v.reg["anchored"], **{k: x for k, x in v.reg_detail.items() if k != "matched"}},
            "dimension_handles": [dm["dxf_handle"] for dm in v.vdims]} for v in views],
        "features": uni_features,
        "dimension_links": dim_links,
        "annotations": annotations,
        "gnn_regions": [{"id": g["id"], "faces": g["faces"], "class": face_cls[g["faces"][0]]} for g in model.gnn_groups],
        "checks": checks,
        "unmatched": {"2d_dimensions": unmatched_dims,
                      "2d_geometry_skipped": skipped,
                      "2d_fragments": [{"entities": [e["handle"] for e in f["entities"]],
                                        "bbox": [round(x, 2) for x in f["bbox"]]} for f in frags],
                      "3d_features_without_drawing_evidence": [f["id"] for f in uni_features if f["status"] == "no_drawing_evidence"]},
        "stats": stats,
    }
    json.dump(unified, open(a.out, "w"), indent=1)
    print(json.dumps(stats, indent=1))


if __name__ == "__main__":
    main()
