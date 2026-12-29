#!/usr/bin/env bash
# Copy shared K1 assets/policies/motions from booster/ (already in this repo)
# into isaac/ so the Antioch project is self-contained. The aim-kick
# checkpoint (policies/k1_kick_aim.pt) and the Isaac-tuned MJCF
# (assets/K1/K1_22dof.xml) are committed here because they are not on main.
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p policies motions assets/K1/meshes
cp ../booster/policies/k1_walk.pt policies/
cp ../booster/motions/kick_L_p000_t01_mirror.pt ../booster/motions/kick_R_p000_t01.pt ../booster/motions/kick_R_p000_t01_swing15.pt motions/
cp ../booster/assets/K1/meshes/*.STL assets/K1/meshes/
cp ../booster/assets/K1/LICENSE ../booster/assets/K1/UPSTREAM.txt assets/K1/ 2>/dev/null || true
echo "isaac assets ready"
