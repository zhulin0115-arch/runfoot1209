"""Measure enabled physical collision meshes, including USD instance proxies."""
import math
from pxr import Usd, UsdGeom, UsdPhysics


def collision_envelope(link):
    # Collision geometry may be guide-purpose and live in instance proxies.
    # Require an enabled PhysicsCollisionAPI on a boundable prim; visual meshes
    # are never used as a fallback and the source asset is not modified.
    cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(),
        [UsdGeom.Tokens.default_, UsdGeom.Tokens.proxy, UsdGeom.Tokens.render, UsdGeom.Tokens.guide],
        useExtentsHint=False, ignoreVisibility=True)
    bounds = []
    paths = []
    for prim in Usd.PrimRange(link, Usd.TraverseInstanceProxies()):
        if not prim.HasAPI(UsdPhysics.CollisionAPI) or not UsdGeom.Boundable(prim):
            continue
        if UsdPhysics.CollisionAPI(prim).GetCollisionEnabledAttr().Get() is False:
            continue
        box = cache.ComputeRelativeBound(prim, link).ComputeAlignedRange()
        if not box.IsEmpty():
            bounds.append((list(box.GetMin()), list(box.GetMax())))
            paths.append(str(prim.GetPath()))
    if not bounds:
        raise RuntimeError('No foot collision geometry found')
    low = [min(lo[i] for lo, hi in bounds) for i in range(3)]
    high = [max(hi[i] for lo, hi in bounds) for i in range(3)]
    full = [high[i] - low[i] for i in range(3)]
    if not all(math.isfinite(x) for x in low + high + full):
        raise RuntimeError('Nonfinite foot collision geometry')
    if not (0.15 < full[0] < 0.4 and 0.05 < full[1] < 0.2 and 0.005 < full[2] < 0.15):
        raise RuntimeError('Unexpected foot envelope, refusing guessed geometry')
    return {'offset': [(high[i] + low[i]) / 2 for i in range(3)],
            'half_size': [x / 2 for x in full], 'full_size': full, 'collision_paths': paths}