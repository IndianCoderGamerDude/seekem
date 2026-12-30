import copy
import math
from functools import lru_cache
from rdkit import Chem
from rdkit.Chem import AllChem, rdMolTransforms

HALOGENS = {"F", "Cl", "Br", "I"}

# Metals that typically act as electron-donating reducing agents rather than Brønsted bases
REDUCING_METALS = {3, 11, 12, 13, 19, 20, 26, 30, 50}  # Li, Na, Mg, Al, K, Ca, Fe, Zn, Sn

# Approximate van der Waals radii (Å) for real 3D steric clash detection
VDW_RADII = {
    "H": 1.20, "C": 1.70, "N": 1.55, "O": 1.52,
    "F": 1.47, "P": 1.80, "S": 1.80, "Cl": 1.75,
    "Br": 1.85, "I": 1.98,
}

MEDIUM_NOTES = {
    "polar_aprotic": "Polar aprotic solvent accelerates SN2 (unsolvated nucleophile).",
    "polar_protic": "Polar protic solvent stabilizes ions/carbocations (favors SN1/E1).",
    "acidic": "Acidic medium (protonates bases/carbonyls).",
    "basic": "Basic medium (deprotonates donors, supports E2/SN2).",
    "neutral": "Neutral medium.",
}


def _vec_sub(a, b):
    return (a[0] - b[0], a[1] - b[1], a[2] - b[2])


def _vec_dot(a, b):
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


def _vec_cross(a, b):
    return (
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    )


def _vec_dist(a, b):
    return math.sqrt((a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2 + (a[2] - b[2]) ** 2)


def _vec_norm(v):
    n = math.sqrt(v[0] ** 2 + v[1] ** 2 + v[2] ** 2) or 1e-9
    return (v[0] / n, v[1] / n, v[2] / n)


def _rotate_vec(v, src_dir, dst_dir):
    """Rotates vector v so unit vector src_dir aligns with unit vector dst_dir."""
    s = _vec_norm(src_dir)
    d = _vec_norm(dst_dir)
    c = max(-1.0, min(1.0, _vec_dot(s, d)))

    if c > 0.9999:
        return v
    if c < -0.9999:
        perp = _vec_cross(s, (1.0, 0.0, 0.0))
        if _vec_dot(perp, perp) < 1e-6:
            perp = _vec_cross(s, (0.0, 1.0, 0.0))
        ax = _vec_norm(perp)
        return (
            2 * _vec_dot(ax, v) * ax[0] - v[0],
            2 * _vec_dot(ax, v) * ax[1] - v[1],
            2 * _vec_dot(ax, v) * ax[2] - v[2],
        )

    axis = _vec_cross(s, d)
    k = 1.0 / (1.0 + c)
    cv = _vec_cross(axis, v)
    ccv = _vec_cross(axis, cv)
    return (
        v[0] + cv[0] + ccv[0] * k,
        v[1] + cv[1] + ccv[1] * k,
        v[2] + cv[2] + ccv[2] * k,
    )


SPECTATOR_CATIONS = {3, 11, 19}  # Li+, Na+, K+

def classify_reagent(smiles: str, medium: str = "neutral") -> dict:
    """Dynamically classifies reagent capabilities from its RDKit molecular graph."""
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return {"valid": False, "error": f"Invalid reagent SMILES: {smiles}"}

    # Split salts/counterions (e.g. [K+].[OH-] -> [K+], [OH-])
    frags = Chem.GetMolFrags(mol, asMols=True)
    active_frags = [
        f for f in frags
        if not (
            f.GetNumAtoms() == 1
            and f.GetAtomWithIdx(0).GetAtomicNum() in SPECTATOR_CATIONS
            and f.GetAtomWithIdx(0).GetFormalCharge() > 0
        )
    ] or list(frags)

    # Pick the most negatively charged (or primary) reactive fragment
    active_mol = min(active_frags, key=lambda f: Chem.GetFormalCharge(f))
    atoms = list(active_mol.GetAtoms())
    formal_charge = Chem.GetFormalCharge(active_mol)
    heavy_count = sum(1 for a in atoms if a.GetSymbol() != "H")

    is_metal_reducer = (
        len(atoms) == 1
        and atoms[0].GetAtomicNum() in REDUCING_METALS
        and atoms[0].GetFormalCharge() == 0
    )
    has_lone_pair_donor = any(
        a.GetAtomicNum() in {7, 8, 15, 16} and a.GetTotalValence() < 4
        for a in atoms
    )
    is_hydride = any(a.GetAtomicNum() == 1 and a.GetFormalCharge() == -1 for a in atoms)
    is_raw_strong_base = (formal_charge < 0 and has_lone_pair_donor) or is_hydride
    is_nucleophile = (formal_charge < 0 and not is_metal_reducer) or is_hydride or (
        formal_charge == 0 and has_lone_pair_donor and not is_metal_reducer
    )
    is_electrophile = formal_charge > 0 and not is_metal_reducer

    # Strong bases are quenched/protonated in acidic medium
    effective_strong_base = False if medium == "acidic" else is_raw_strong_base
    is_bulky = effective_strong_base and heavy_count >= 5

    return {
        "valid": True,
        "smiles": smiles,
        "active_smiles": Chem.MolToSmiles(active_mol),
        "formal_charge": formal_charge,
        "is_metal_reducer": is_metal_reducer,
        "is_hydride": is_hydride,
        "is_strong_base": effective_strong_base,
        "is_bulky": is_bulky,
        "is_nucleophile": is_nucleophile,
        "is_electrophile": is_electrophile,
        "medium": medium,
    }

def validate_mechanism(sub_smiles: str, reag_smiles: str, rxn_type: str, medium: str = "neutral") -> dict:
    """Validates substrate/reagent/medium compatibility before building 3D geometry."""
    medium = medium.lower()
    rxn_type = rxn_type.lower()

    sub = Chem.MolFromSmiles(sub_smiles)
    if sub is None:
        return {"ok": False, "reason": f"Invalid substrate SMILES: {sub_smiles}"}

    reag = classify_reagent(reag_smiles, medium)
    if not reag["valid"]:
        return {"ok": False, "reason": reag["error"]}

    # Dynamic SMARTS motif checks (no hardcoded molecule names)
    is_vicinal_dihalide = sub.HasSubstructMatch(Chem.MolFromSmarts("[C]([F,Cl,Br,I])-[C]([F,Cl,Br,I])"))
    has_cx = sub.HasSubstructMatch(Chem.MolFromSmarts("[C]-[F,Cl,Br,I]"))
    has_beta_h = sub.HasSubstructMatch(Chem.MolFromSmarts("[C;H1,H2,H3]-[C]-[F,Cl,Br,I]"))

    # 1. Metallic reducing agents
    if reag["is_metal_reducer"]:
        if rxn_type == "e2":
            if is_vicinal_dihalide:
                return {
                    "ok": False,
                    "reason": (
                        f"'{reag_smiles}' is a metallic reducing agent, not a Brønsted base. "
                        "With a vicinal dihalide, it performs reductive debromination (SET) instead of E2."
                    ),
                }
            return {
                "ok": False,
                "reason": (
                    f"'{reag_smiles}' is a metallic reducing agent, not a Brønsted base—classic E2 "
                    "does not occur on a monohalide with this reagent."
                ),
            }
        if rxn_type in ("sn2", "sn1", "e1", "adn"):
            return {
                "ok": False,
                "reason": (
                    f"'{reag_smiles}' is a metallic reducing agent (electron donor), not a standard "
                    f"nucleophile/base for {rxn_type.upper()}."
                ),
            }

    # 2. Medium-specific gating per mechanism
    if rxn_type == "e2":
        if medium == "acidic":
            return {
                "ok": False,
                "reason": "Classic E2 requires a strong base, which is quenched/protonated in an acidic medium.",
            }
        if not reag["is_strong_base"] and reag["formal_charge"] <= 0:
            return {
                "ok": False,
                "reason": (
                    f"'{reag_smiles}' lacks sufficient Brønsted basicity (negative donor or hydride) "
                    "for a concerted E2 elimination."
                ),
            }
        if not (has_cx and has_beta_h):
            return {
                "ok": False,
                "reason": "Substrate lacks a leaving group (C–X) with a β-hydrogen required for E2.",
            }

    elif rxn_type == "sn2":
        if medium == "acidic" and reag["formal_charge"] < 0:
            return {
                "ok": False,
                "reason": (
                    f"In acidic medium, anionic nucleophile '{reag_smiles}' is protonated into a weak "
                    "neutral conjugate, suppressing SN2."
                ),
            }

    elif rxn_type in ("sn1", "e1"):
        if medium == "basic" and reag["is_strong_base"]:
            return {
                "ok": False,
                "reason": (
                    f"Strongly basic medium favors concerted E2/SN2 over a unimolecular "
                    f"{rxn_type.upper()} carbocation pathway."
                ),
            }

    elif rxn_type == "adn":
        if medium == "acidic" and (reag["is_hydride"] or reag["formal_charge"] < 0):
            return {
                "ok": False,
                "reason": (
                    f"'{reag_smiles}' is quenched/decomposed in acidic medium. Switch to neutral or "
                    "basic medium for anionic nucleophilic addition."
                ),
            }

    elif rxn_type == "sear":
        if medium == "basic":
            return {
                "ok": False,
                "reason": "SEAr with cationic electrophiles requires acidic/Lewis-acidic conditions, not a basic medium.",
            }

    return {"ok": True, "reagent_profile": reag}


@lru_cache(maxsize=64)
def _cached_mol_data(smiles: str):
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        raise ValueError(f"Invalid SMILES: {smiles}")
    mol = Chem.AddHs(mol)
    status = AllChem.EmbedMolecule(mol, AllChem.ETKDG())
    if status != 0:
        AllChem.EmbedMolecule(mol, useRandomCoords=True)
    try:
        AllChem.MMFFOptimizeMolecule(mol)
    except Exception:
        pass

    AllChem.ComputeGasteigerCharges(mol)
    conf = mol.GetConformer()
    atoms = []
    for a in mol.GetAtoms():
        p = conf.GetAtomPosition(a.GetIdx())
        raw_q = a.GetProp("_GasteigerCharge") if a.HasProp("_GasteigerCharge") else "0.0"
        q = float(raw_q) if raw_q not in ("nan", "inf", "-inf") else 0.0
        atoms.append({
            "id": a.GetIdx(),
            "symbol": a.GetSymbol(),
            "x": round(p.x, 4),
            "y": round(p.y, 4),
            "z": round(p.z, 4),
            "charge": round(q, 3),
        })

    Chem.Kekulize(mol, clearAromaticFlags=False)
    bonds = [
        {
            "start": b.GetBeginAtomIdx(),
            "end": b.GetEndAtomIdx(),
            "order": b.GetBondTypeAsDouble(),
        }
        for b in mol.GetBonds()
    ]
    return mol, conf, atoms, bonds


def _mol_to_atoms_bonds(smiles: str):
    mol, conf, atoms, bonds = _cached_mol_data(smiles)
    return mol, conf, copy.deepcopy(atoms), copy.deepcopy(bonds)


def _compute_steric_clash(atoms, reag_ids, ignore_ids) -> float:
    """Computes real 3D van der Waals overlap penalty between reagent and substrate atoms."""
    penalty = 0.0
    sub_atoms = [a for a in atoms if a["id"] not in reag_ids and a["id"] not in ignore_ids]
    reag_atoms = [a for a in atoms if a["id"] in reag_ids]
    for ra in reag_atoms:
        rp = (ra["x"], ra["y"], ra["z"])
        r1 = VDW_RADII.get(ra["symbol"], 1.70)
        for sa in sub_atoms:
            sp = (sa["x"], sa["y"], sa["z"])
            r2 = VDW_RADII.get(sa["symbol"], 1.70)
            dist = _vec_dist(rp, sp)
            min_allowed = (r1 + r2) * 0.82
            if dist < min_allowed:
                overlap = min_allowed - dist
                penalty += overlap ** 2
    return round(penalty, 3)


def _compute_frame_energy(frame_atoms, breaking_bonds=None, forming_bond=None, sub_mol=None) -> float:
    """Computes relative energy using MMFF94 strain (when available) + steric/bond-stretch terms."""
    by_id = {a["id"]: a for a in frame_atoms}
    e = 0.0

    if sub_mol is not None:
        try:
            tmp_mol = Chem.Mol(sub_mol)
            tmp_conf = tmp_mol.GetConformer()
            for idx in range(tmp_mol.GetNumAtoms()):
                if idx in by_id:
                    tmp_conf.SetAtomPosition(idx, (by_id[idx]["x"], by_id[idx]["y"], by_id[idx]["z"]))
            props = AllChem.MMFFGetMoleculeProperties(tmp_mol)
            if props is not None:
                ff = AllChem.MMFFGetMoleculeForceField(tmp_mol, props)
                if ff is not None:
                    e += min(ff.CalcEnergy(), 500.0) * 0.05
        except Exception:
            pass

    breaking_sets = [set(pair) for pair in (breaking_bonds or [])]
    forming_set = set(forming_bond) if forming_bond else None

    n = len(frame_atoms)
    for i in range(n):
        a1 = frame_atoms[i]
        p1 = (a1["x"], a1["y"], a1["z"])
        r1 = VDW_RADII.get(a1["symbol"], 1.70)
        for j in range(i + 1, n):
            a2 = frame_atoms[j]
            pair_set = {a1["id"], a2["id"]}
            if any(pair_set == bs for bs in breaking_sets):
                continue
            if forming_set and pair_set == forming_set:
                continue
            p2 = (a2["x"], a2["y"], a2["z"])
            r2 = VDW_RADII.get(a2["symbol"], 1.70)
            d = _vec_dist(p1, p2)
            ratio = (r1 + r2) * 0.65 / max(d, 0.4)
            if ratio > 1.0:
                e += (ratio - 1.0) ** 2 * 10.0

    for bb in (breaking_bonds or []):
        if bb[0] in by_id and bb[1] in by_id:
            p1 = (by_id[bb[0]]["x"], by_id[bb[0]]["y"], by_id[bb[0]]["z"])
            p2 = (by_id[bb[1]]["x"], by_id[bb[1]]["y"], by_id[bb[1]]["z"])
            d = _vec_dist(p1, p2)
            e += 4.0 * (1.0 - math.exp(-0.9 * max(0.0, d - 1.8)))

    if forming_bond and forming_bond[0] in by_id and forming_bond[1] in by_id:
        p1 = (by_id[forming_bond[0]]["x"], by_id[forming_bond[0]]["y"], by_id[forming_bond[0]]["z"])
        p2 = (by_id[forming_bond[1]]["x"], by_id[forming_bond[1]]["y"], by_id[forming_bond[1]]["z"])
        d = _vec_dist(p1, p2)
        e += 3.5 * (1.0 - math.exp(-0.8 * max(0.0, d - 1.48)))

    return e


def _compute_energy_profile(
    r_atoms, p_atoms, breaking_bonds=None, forming_bond=None, i_atoms=None, sub_mol=None, steps: int = 9
):
    """Generates a normalized energy profile directly from interpolated 3D frames."""
    raw = []
    for k in range(steps):
        t = k / (steps - 1)
        if i_atoms is not None:
            if t <= 0.5:
                u = t * 2.0
                a_src, a_dst = r_atoms, i_atoms
            else:
                u = (t - 0.5) * 2.0
                a_src, a_dst = i_atoms, p_atoms
        else:
            u = t
            a_src, a_dst = r_atoms, p_atoms

        frame = [
            {
                **a_src[idx],
                "x": a_src[idx]["x"] + (a_dst[idx]["x"] - a_src[idx]["x"]) * u,
                "y": a_src[idx]["y"] + (a_dst[idx]["y"] - a_src[idx]["y"]) * u,
                "z": a_src[idx]["z"] + (a_dst[idx]["z"] - a_src[idx]["z"]) * u,
            }
            for idx in range(len(a_src))
        ]
        raw.append(_compute_frame_energy(frame, breaking_bonds, forming_bond, sub_mol=sub_mol))

    lo, hi = min(raw), max(raw)
    span = (hi - lo) or 1.0
    return [round(0.14 + 0.82 * ((val - lo) / span), 2) for val in raw]


def build_3d_molecule(smiles: str) -> dict:
    _, _, atoms, bonds = _mol_to_atoms_bonds(smiles)
    return {"atoms": atoms, "bonds": bonds}


def _find_reagent_donor(reag_mol, prefer_positive: bool = False) -> int:
    if prefer_positive:
        for a in reag_mol.GetAtoms():
            if a.GetFormalCharge() > 0:
                return a.GetIdx()
        for sym in ("N", "Br", "Cl", "C"):
            for a in reag_mol.GetAtoms():
                if a.GetSymbol() == sym:
                    return a.GetIdx()
        return 0

    for a in reag_mol.GetAtoms():
        if a.GetFormalCharge() < 0:
            return a.GetIdx()
    for sym in ("N", "S", "P", "O", "I", "Br", "Cl"):
        for a in reag_mol.GetAtoms():
            if a.GetSymbol() == sym:
                return a.GetIdx()
    return 0


def _append_reagent(
    r_atoms,
    r_bonds,
    reag_smiles: str,
    target_pos: tuple,
    away_dir: tuple = None,
    prefer_positive: bool = False,
):
    reag_mol, reag_conf, reag_atoms, reag_bonds = _mol_to_atoms_bonds(reag_smiles)
    local_donor = _find_reagent_donor(reag_mol, prefer_positive=prefer_positive)
    donor_p = reag_conf.GetAtomPosition(local_donor)
    dp = (donor_p.x, donor_p.y, donor_p.z)

    neighbors = list(reag_mol.GetAtomWithIdx(local_donor).GetNeighbors())
    src_dir = None
    if neighbors and away_dir is not None:
        cx = sum(reag_conf.GetAtomPosition(n.GetIdx()).x - dp[0] for n in neighbors) / len(neighbors)
        cy = sum(reag_conf.GetAtomPosition(n.GetIdx()).y - dp[1] for n in neighbors) / len(neighbors)
        cz = sum(reag_conf.GetAtomPosition(n.GetIdx()).z - dp[2] for n in neighbors) / len(neighbors)
        if math.sqrt(cx * cx + cy * cy + cz * cz) > 1e-4:
            src_dir = _vec_norm((cx, cy, cz))

    offset = len(r_atoms)
    reag_ids = set()
    for a in reag_atoms:
        new_id = a["id"] + offset
        reag_ids.add(new_id)
        rel = (a["x"] - dp[0], a["y"] - dp[1], a["z"] - dp[2])
        if src_dir is not None:
            rel = _rotate_vec(rel, src_dir, away_dir)
        r_atoms.append({
            "id": new_id,
            "symbol": a["symbol"],
            "x": round(target_pos[0] + rel[0], 4),
            "y": round(target_pos[1] + rel[1], 4),
            "z": round(target_pos[2] + rel[2], 4),
            "charge": a["charge"],
        })

    for b in reag_bonds:
        r_bonds.append({
            "start": b["start"] + offset,
            "end": b["end"] + offset,
            "order": b.get("order", 1.0),
        })

    donor_global_id = local_donor + offset
    donor_sym = reag_mol.GetAtomWithIdx(local_donor).GetSymbol()
    return donor_global_id, reag_ids, donor_sym, reag_mol.GetAtomWithIdx(local_donor).GetFormalCharge()


def _find_cx_bond(mol):
    for bond in mol.GetBonds():
        a1, a2 = bond.GetBeginAtom(), bond.GetEndAtom()
        if a1.GetSymbol() in HALOGENS and a2.GetSymbol() == "C":
            return a1.GetIdx(), a2.GetIdx()
        if a2.GetSymbol() in HALOGENS and a1.GetSymbol() == "C":
            return a2.GetIdx(), a1.GetIdx()
    return None, None


def _collect_substituent_ids(mol, c_idx: int, lg_idx: int) -> set:
    """Collects all atoms belonging to the non-leaving-group substituents on c_idx."""
    visited = {c_idx, lg_idx}
    substituent_ids = set()
    stack = [n.GetIdx() for n in mol.GetAtomWithIdx(c_idx).GetNeighbors() if n.GetIdx() != lg_idx]
    while stack:
        curr = stack.pop()
        if curr in visited:
            continue
        visited.add(curr)
        substituent_ids.add(curr)
        for nxt in mol.GetAtomWithIdx(curr).GetNeighbors():
            if nxt.GetIdx() not in visited:
                stack.append(nxt.GetIdx())
    return substituent_ids


def _nu_charge_track(nu_fc: int, nu_raw_q: float):
    """Returns [start, mid, end] formal/partial charges for anionic or neutral nucleophiles."""
    q0 = -1.0 if nu_fc < 0 else nu_raw_q
    q1 = 0.0 if nu_fc < 0 else 1.0
    return [q0, round((q0 + q1) / 2.0, 2), q1]


def build_sn2_reaction(smiles: str = "CCBr", reagent: str = "[OH-]") -> dict:
    mol, conf, r_atoms, bonds = _mol_to_atoms_bonds(smiles)
    lg_idx, c_idx = _find_cx_bond(mol)
    if lg_idx is None:
        raise ValueError("No carbon–halogen (C–F/Cl/Br/I) bond found for SN2.")
    c_atom = mol.GetAtomWithIdx(c_idx)
    if c_atom.GetIsAromatic() or c_atom.GetHybridization() != Chem.HybridizationType.SP3:
        raise ValueError(
            f"Aryl/vinyl halides ({c_atom.GetHybridization().name.lower()} carbon) do not undergo SN2—"
            "backside attack is blocked by the double bond/ring."
        )

    carbon_neighbors = sum(1 for n in c_atom.GetNeighbors() if n.GetSymbol() == "C")
    if carbon_neighbors >= 3:
        raise ValueError(
            f"Tertiary substrate '{smiles}' (3° carbon) does not undergo backside SN2—"
            "try E2 or SN1 instead."
        )

    c_pos = conf.GetAtomPosition(c_idx)
    lg_pos = conf.GetAtomPosition(lg_idx)
    ux, uy, uz = _vec_norm(_vec_sub((lg_pos.x, lg_pos.y, lg_pos.z), (c_pos.x, c_pos.y, c_pos.z)))

    start_target = (c_pos.x - ux * 3.4, c_pos.y - uy * 3.4, c_pos.z - uz * 3.4)
    end_target = (c_pos.x - ux * 1.48, c_pos.y - uy * 1.48, c_pos.z - uz * 1.48)
    nu_delta = _vec_sub(end_target, start_target)

    away_dir = (-ux, -uy, -uz)
    nu_idx, reag_ids, nu_sym, nu_fc = _append_reagent(r_atoms, bonds, reagent, start_target, away_dir)
    if nu_fc > 0:
        raise ValueError(
            f"'{reagent}' is an electrophile (formal charge +{nu_fc}), not a nucleophile."
        )

    ts_atoms = []
    for a in r_atoms:
        if a["id"] in reag_ids:
            ts_atoms.append({
                **a,
                "x": a["x"] + nu_delta[0] * 0.85,
                "y": a["y"] + nu_delta[1] * 0.85,
                "z": a["z"] + nu_delta[2] * 0.85,
            })
        else:
            ts_atoms.append(a)
    alpha_h_ids = {n.GetIdx() for n in mol.GetAtomWithIdx(c_idx).GetNeighbors() if n.GetSymbol() == "H"}
    clash = _compute_steric_clash(ts_atoms, reag_ids, ignore_ids={c_idx, lg_idx} | alpha_h_ids)
    if clash > 2.0:
        raise ValueError(
            f"3D steric clash too high (clash score {clash:.2f}) for backside SN2 attack between "
            f"'{smiles}' and '{reagent}'. Try E2 or SN1 instead."
        )

    invert_ids = _collect_substituent_ids(mol, c_idx, lg_idx)
    p_atoms = []
    for a in r_atoms:
        x, y, z = a["x"], a["y"], a["z"]
        if a["id"] == lg_idx:
            x, y, z = c_pos.x + ux * 3.6, c_pos.y + uy * 3.6, c_pos.z + uz * 3.6
        elif a["id"] in reag_ids:
            x, y, z = x + nu_delta[0], y + nu_delta[1], z + nu_delta[2]
        elif a["id"] in invert_ids:
            vx, vy, vz = x - c_pos.x, y - c_pos.y, z - c_pos.z
            proj = vx * ux + vy * uy + vz * uz
            x, y, z = x - 2 * proj * ux, y - 2 * proj * uy, z - 2 * proj * uz
        p_atoms.append({**a, "x": round(x, 4), "y": round(y, 4), "z": round(z, 4)})

    lg_sym = mol.GetAtomWithIdx(lg_idx).GetSymbol()
    q_c0 = r_atoms[c_idx]["charge"]
    q_lg0 = r_atoms[lg_idx]["charge"]
    breaking_bonds = [[c_idx, lg_idx]]

    return {
        "type": "sn2",
        "reactants": r_atoms,
        "products": p_atoms,
        "stages": [r_atoms, p_atoms],
        "bonds": bonds,
        "breaking_bond": breaking_bonds[0],
        "breaking_bonds": breaking_bonds,
        "forming_bond": [nu_idx, c_idx],
        "bond_order_track": {},
        "target_atom": c_idx,
        "orbital": {"atom": c_idx, "axis": [-ux, -uy, -uz], "type": "sigma_star"},
        "electron_transfers": [
            {"from": nu_idx, "to": c_idx, "count": 2},
            {"from": c_idx, "to": lg_idx, "count": 2},
        ],
        "charge_track": {
            str(nu_idx): _nu_charge_track(nu_fc, r_atoms[nu_idx]["charge"]),
            str(c_idx): [max(0.08, q_c0), 0.1, max(0.06, q_c0 * 0.7)],
            str(lg_idx): [min(-0.1, q_lg0), -0.55, -1.0],
        },
        "energy_profile": _compute_energy_profile(
            r_atoms, p_atoms, breaking_bonds, [nu_idx, c_idx], sub_mol=mol
        ),
        "reactant_label": f"Reactants: {smiles} + {reagent}",
        "ts_label": f"Transition State: [{nu_sym} ··· C ··· {lg_sym}] (steric clash: {clash:.2f})",
        "product_label": f"Products: Substituted + {lg_sym}⁻ (Walden inversion)",
    }


def build_sn1_reaction(smiles: str = "CC(C)(C)Br", reagent: str = "[OH-]") -> dict:
    mol, conf, r_atoms, bonds = _mol_to_atoms_bonds(smiles)
    lg_idx, c_idx = _find_cx_bond(mol)
    if lg_idx is None:
        raise ValueError("No C–X (F/Cl/Br/I) bond found for SN1.")
    c_atom = mol.GetAtomWithIdx(c_idx)
    if c_atom.GetIsAromatic() or c_atom.GetHybridization() != Chem.HybridizationType.SP3:
        raise ValueError(
            f"Aryl/vinyl halides ({c_atom.GetHybridization().name.lower()} carbon) do not undergo SN1—"
            "the resulting cation is too unstable."
        )

    c_pos = conf.GetAtomPosition(c_idx)
    lg_pos = conf.GetAtomPosition(lg_idx)
    ux, uy, uz = _vec_norm(_vec_sub((lg_pos.x, lg_pos.y, lg_pos.z), (c_pos.x, c_pos.y, c_pos.z)))

    start_target = (c_pos.x - ux * 3.8, c_pos.y - uy * 3.8, c_pos.z - uz * 3.8)
    end_target = (c_pos.x - ux * 1.48, c_pos.y - uy * 1.48, c_pos.z - uz * 1.48)
    nu_delta = _vec_sub(end_target, start_target)

    away_dir = (-ux, -uy, -uz)
    nu_idx, reag_ids, nu_sym, nu_fc = _append_reagent(r_atoms, bonds, reagent, start_target, away_dir)
    if nu_fc > 0:
        raise ValueError(f"'{reagent}' is an electrophile (formal charge +{nu_fc}), not a nucleophile.")

    flatten_ids = _collect_substituent_ids(mol, c_idx, lg_idx)
    i_atoms = []
    for a in r_atoms:
        x, y, z = a["x"], a["y"], a["z"]
        if a["id"] == lg_idx:
            x, y, z = c_pos.x + ux * 4.2, c_pos.y + uy * 4.2, c_pos.z + uz * 4.2
        elif a["id"] in flatten_ids:
            vx, vy, vz = x - c_pos.x, y - c_pos.y, z - c_pos.z
            proj = vx * ux + vy * uy + vz * uz
            x, y, z = x - proj * ux, y - proj * uy, z - proj * uz
        i_atoms.append({**a, "x": round(x, 4), "y": round(y, 4), "z": round(z, 4)})

    p_atoms = []
    for a in r_atoms:
        x, y, z = a["x"], a["y"], a["z"]
        if a["id"] == lg_idx:
            x, y, z = c_pos.x + ux * 4.2, c_pos.y + uy * 4.2, c_pos.z + uz * 4.2
        elif a["id"] in reag_ids:
            x, y, z = x + nu_delta[0], y + nu_delta[1], z + nu_delta[2]
        p_atoms.append({**a, "x": round(x, 4), "y": round(y, 4), "z": round(z, 4)})

    lg_sym = mol.GetAtomWithIdx(lg_idx).GetSymbol()
    q_nu_track = _nu_charge_track(nu_fc, r_atoms[nu_idx]["charge"])
    breaking_bonds = [[c_idx, lg_idx]]

    return {
        "type": "sn1",
        "reactants": r_atoms,
        "intermediate": i_atoms,
        "products": p_atoms,
        "stages": [r_atoms, i_atoms, p_atoms],
        "bonds": bonds,
        "breaking_bond": breaking_bonds[0],
        "breaking_bonds": breaking_bonds,
        "forming_bond": [nu_idx, c_idx],
        "bond_order_track": {},
        "target_atom": c_idx,
        "orbital": {"atom": c_idx, "axis": [ux, uy, uz], "type": "empty_p"},
        "electron_transfers": [
            {"from": c_idx, "to": lg_idx, "start_t": 0.0, "end_t": 0.45, "count": 2},
            {"from": nu_idx, "to": c_idx, "start_t": 0.55, "end_t": 0.95, "count": 2},
        ],
        "charge_track": {
            str(nu_idx): [q_nu_track[0], q_nu_track[0], q_nu_track[2]],
            str(c_idx): [max(0.1, r_atoms[c_idx]["charge"]), 1.0, 0.08],
            str(lg_idx): [min(-0.1, r_atoms[lg_idx]["charge"]), -1.0, -1.0],
        },
        "energy_profile": _compute_energy_profile(
            r_atoms, p_atoms, breaking_bonds, [nu_idx, c_idx], i_atoms=i_atoms, sub_mol=mol
        ),
        "reactant_label": f"Step 1: {smiles} (C–{lg_sym} heterolysis)",
        "ts_label": f"Intermediate: Planar sp² Carbocation (C⁺) + {lg_sym}⁻",
        "product_label": f"Step 2: {reagent} attacks C⁺ → Product + {lg_sym}⁻",
    }


def build_e2_reaction(smiles: str = "CCBr", reagent: str = "[OH-]") -> dict:
    mol, conf, r_atoms, bonds = _mol_to_atoms_bonds(smiles)
    lg_idx, c_alpha = _find_cx_bond(mol)
    if lg_idx is None:
        raise ValueError("No C–X bond found for E2.")

        # Determine whether to favor Zaitsev (more substituted) or Hofmann (less substituted)
    is_bulky, _ = _classify_reagent_for_alkyl_halide(reagent)

    best = None
    best_score = -9999.0
    for n in mol.GetAtomWithIdx(c_alpha).GetNeighbors():
        if n.GetSymbol() == "C":
            # Substitution degree of the resulting alkene carbon (more C neighbors = more substituted)
            beta_deg = sum(1 for bn in n.GetNeighbors() if bn.GetSymbol() == "C" and bn.GetIdx() != c_alpha)
            for h in n.GetNeighbors():
                if h.GetSymbol() == "H":
                    try:
                        dih = abs(rdMolTransforms.GetDihedralDeg(conf, lg_idx, c_alpha, n.GetIdx(), h.GetIdx()))
                        diff = abs(180.0 - dih)
                    except Exception:
                        diff = 90.0

                    # Strong bonus for Zaitsev (small base) or Hofmann (bulky base), plus dihedral tie-breaker
                    regio_score = (-beta_deg * 100.0) if is_bulky else (beta_deg * 100.0)
                    score = regio_score - diff
                    if score > best_score:
                        best_score = score
                        best = (n.GetIdx(), h.GetIdx(), 180.0 - diff)

    if best is None:
        raise ValueError("No β-hydrogen found for E2 elimination.")
    c_beta, h_beta, dih_deg = best

    lg_p = conf.GetAtomPosition(lg_idx)
    ca_p = conf.GetAtomPosition(c_alpha)
    hb_p = conf.GetAtomPosition(h_beta)
    cb_p = conf.GetAtomPosition(c_beta)

    ux_h, uy_h, uz_h = _vec_norm(_vec_sub((hb_p.x, hb_p.y, hb_p.z), (cb_p.x, cb_p.y, cb_p.z)))
    ux_x, uy_x, uz_x = _vec_norm(_vec_sub((lg_p.x, lg_p.y, lg_p.z), (ca_p.x, ca_p.y, ca_p.z)))

    start_target = (hb_p.x + ux_h * 1.65, hb_p.y + uy_h * 1.65, hb_p.z + uz_h * 1.65)
    away_dir = (ux_h, uy_h, uz_h)
    nu_idx, reag_ids, nu_sym, nu_fc = _append_reagent(r_atoms, bonds, reagent, start_target, away_dir)
    if nu_fc > 0:
        raise ValueError(f"'{reagent}' is an electrophile (formal charge +{nu_fc}), not a base for E2.")

    p_atoms = []
    for a in r_atoms:
        x, y, z = a["x"], a["y"], a["z"]
        if a["id"] == lg_idx:
            x, y, z = ca_p.x + ux_x * 3.8, ca_p.y + uy_x * 3.8, ca_p.z + uz_x * 3.8
        elif a["id"] == h_beta:
            x, y, z = hb_p.x + ux_h * 0.65, hb_p.y + uy_h * 0.65, hb_p.z + uz_h * 0.65
        p_atoms.append({**a, "x": round(x, 4), "y": round(y, 4), "z": round(z, 4)})

    lg_sym = mol.GetAtomWithIdx(lg_idx).GetSymbol()
    breaking_bonds = [[c_alpha, lg_idx], [c_beta, h_beta]]

    return {
        "type": "e2",
        "reactants": r_atoms,
        "products": p_atoms,
        "stages": [r_atoms, p_atoms],
        "bonds": bonds,
        "breaking_bond": breaking_bonds[0],
        "breaking_bonds": breaking_bonds,
        "forming_bond": [nu_idx, h_beta],
        "bond_order_track": {
            f"{min(c_alpha, c_beta)}-{max(c_alpha, c_beta)}": [1.0, 1.5, 2.0],
        },
        "target_atom": h_beta,
        "orbital": {"atom": c_beta, "axis": [ux_h, uy_h, uz_h], "type": "sigma_star"},
        "electron_transfers": [
            {"from": nu_idx, "to": h_beta, "count": 2},
            {"from": h_beta, "to": c_beta, "count": 2},
            {"from": c_alpha, "to": lg_idx, "count": 2},
        ],
        "charge_track": {
            str(nu_idx): _nu_charge_track(nu_fc, r_atoms[nu_idx]["charge"]),
            str(h_beta): [r_atoms[h_beta]["charge"], 0.25, 0.0],
            str(lg_idx): [min(-0.1, r_atoms[lg_idx]["charge"]), -0.55, -1.0],
        },
        "energy_profile": _compute_energy_profile(
            r_atoms, p_atoms, breaking_bonds, [nu_idx, h_beta], sub_mol=mol
        ),
        "reactant_label": f"Reactants: {smiles} + {reagent} (anti-periplanar ~{int(dih_deg)}°)",
        "ts_label": f"Transition State: [{nu_sym}···H···C=C···{lg_sym}]",
        "product_label": f"Products: Alkene (C=C) + H–{nu_sym} + {lg_sym}⁻",
    }


def build_e1_reaction(smiles: str = "CC(C)(C)Br", reagent: str = "O") -> dict:
    """Two-step E1 elimination: heterolysis to carbocation, then beta-H loss to alkene."""
    mol, conf, r_atoms, bonds = _mol_to_atoms_bonds(smiles)
    lg_idx, c_alpha = _find_cx_bond(mol)
    if lg_idx is None:
        raise ValueError("No C–X bond found for E1.")

    best = None
    for n in mol.GetAtomWithIdx(c_alpha).GetNeighbors():
        if n.GetSymbol() == "C":
            for h in n.GetNeighbors():
                if h.GetSymbol() == "H":
                    best = (n.GetIdx(), h.GetIdx())
                    break
        if best is not None:
            break
    if best is None:
        raise ValueError("No β-hydrogen found for E1 elimination.")
    c_beta, h_beta = best

    lg_p = conf.GetAtomPosition(lg_idx)
    ca_p = conf.GetAtomPosition(c_alpha)
    hb_p = conf.GetAtomPosition(h_beta)
    cb_p = conf.GetAtomPosition(c_beta)

    ux_x, uy_x, uz_x = _vec_norm(_vec_sub((lg_p.x, lg_p.y, lg_p.z), (ca_p.x, ca_p.y, ca_p.z)))
    ux_h, uy_h, uz_h = _vec_norm(_vec_sub((hb_p.x, hb_p.y, hb_p.z), (cb_p.x, cb_p.y, cb_p.z)))

    start_target = (hb_p.x + ux_h * 2.1, hb_p.y + uy_h * 2.1, hb_p.z + uz_h * 2.1)
    nu_idx, _, nu_sym, _ = _append_reagent(r_atoms, bonds, reagent, start_target, (ux_h, uy_h, uz_h))

    flatten_ids = _collect_substituent_ids(mol, c_alpha, lg_idx)
    i_atoms = []
    for a in r_atoms:
        x, y, z = a["x"], a["y"], a["z"]
        if a["id"] == lg_idx:
            x, y, z = ca_p.x + ux_x * 4.2, ca_p.y + uy_x * 4.2, ca_p.z + uz_x * 4.2
        elif a["id"] in flatten_ids:
            vx, vy, vz = x - ca_p.x, y - ca_p.y, z - ca_p.z
            proj = vx * ux_x + vy * uy_x + vz * uz_x
            x, y, z = x - proj * ux_x, y - proj * uy_x, z - proj * uz_x
        i_atoms.append({**a, "x": round(x, 4), "y": round(y, 4), "z": round(z, 4)})

    p_atoms = []
    for a in i_atoms:
        x, y, z = a["x"], a["y"], a["z"]
        if a["id"] == h_beta:
            x, y, z = hb_p.x + ux_h * 0.9, hb_p.y + uy_h * 0.9, hb_p.z + uz_h * 0.9
        p_atoms.append({**a, "x": round(x, 4), "y": round(y, 4), "z": round(z, 4)})

    lg_sym = mol.GetAtomWithIdx(lg_idx).GetSymbol()
    cc_key = f"{min(c_alpha, c_beta)}-{max(c_alpha, c_beta)}"
    breaking_bonds = [[c_alpha, lg_idx], [c_beta, h_beta]]

    return {
        "type": "e1",
        "reactants": r_atoms,
        "intermediate": i_atoms,
        "products": p_atoms,
        "stages": [r_atoms, i_atoms, p_atoms],
        "bonds": bonds,
        "breaking_bond": breaking_bonds[0],
        "breaking_bonds": breaking_bonds,
        "forming_bond": [nu_idx, h_beta],
        "bond_order_track": {cc_key: [1.0, 1.0, 2.0]},
        "hyperconjugation_bonds": [[c_beta, h_beta]],
        "target_atom": c_alpha,
        "orbital": {"atom": c_alpha, "axis": [ux_x, uy_x, uz_x], "type": "empty_p"},
        "electron_transfers": [
            {"from": c_alpha, "to": lg_idx, "start_t": 0.0, "end_t": 0.45, "count": 2},
            {"from": nu_idx, "to": h_beta, "start_t": 0.55, "end_t": 0.90, "count": 2},
            {"from": h_beta, "to": c_beta, "start_t": 0.60, "end_t": 0.95, "count": 2},
        ],
        "charge_track": {
            str(c_alpha): [max(0.1, r_atoms[c_alpha]["charge"]), 1.0, 0.05],
            str(lg_idx): [min(-0.1, r_atoms[lg_idx]["charge"]), -1.0, -1.0],
            str(h_beta): [r_atoms[h_beta]["charge"], 0.25, 0.0],
        },
        "energy_profile": _compute_energy_profile(
            r_atoms, p_atoms, breaking_bonds, [nu_idx, h_beta], i_atoms=i_atoms, sub_mol=mol
        ),
        "reactant_label": f"Step 1: {smiles} (C–{lg_sym} heterolysis)",
        "ts_label": f"Intermediate: Planar sp² Carbocation (C⁺) + {lg_sym}⁻ (hyperconjugation)",
        "product_label": f"Step 2: {nu_sym} abstracts β-H → Alkene (C=C) + {lg_sym}⁻",
    }


def _find_carbonyl(mol):
    """Returns (c_idx, o_carb, is_acyl_deriv) for the first C=O bond."""
    for bond in mol.GetBonds():
        if bond.GetBondTypeAsDouble() == 2.0:
            a1, a2 = bond.GetBeginAtom(), bond.GetEndAtom()
            if {a1.GetSymbol(), a2.GetSymbol()} == {"C", "O"}:
                c_idx = a1.GetIdx() if a1.GetSymbol() == "C" else a2.GetIdx()
                o_carb = a2.GetIdx() if a1.GetSymbol() == "C" else a1.GetIdx()
                is_acyl = any(
                    n.GetIdx() != o_carb and n.GetSymbol() in ("O", "N", "Cl", "Br")
                    for n in mol.GetAtomWithIdx(c_idx).GetNeighbors()
                )
                return c_idx, o_carb, is_acyl
    return None, None, False


def build_adn_reaction(smiles: str = "CC(=O)C", reagent: str = "[C-]#N") -> dict:
    mol, conf, r_atoms, bonds = _mol_to_atoms_bonds(smiles)
    c_idx, o_carb, is_acyl = _find_carbonyl(mol)
    if c_idx is None:
        raise ValueError("No C=O carbonyl bond found for Nucleophilic Addition.")

    c_p = conf.GetAtomPosition(c_idx)
    o_p = conf.GetAtomPosition(o_carb)
    c_xyz = (c_p.x, c_p.y, c_p.z)
    u_co = _vec_norm(_vec_sub((o_p.x, o_p.y, o_p.z), c_xyz))

    other_n = next(
        (n.GetIdx() for n in mol.GetAtomWithIdx(c_idx).GetNeighbors() if n.GetIdx() != o_carb),
        None,
    )
    if other_n is not None:
        np_pos = conf.GetAtomPosition(other_n)
        n_raw = _vec_cross(u_co, _vec_sub((np_pos.x, np_pos.y, np_pos.z), c_xyz))
    else:
        n_raw = _vec_cross(u_co, (0.0, 0.0, 1.0))
    if _vec_dot(n_raw, n_raw) < 1e-6:
        n_raw = _vec_cross(u_co, (1.0, 0.0, 0.0))
    plane_n = _vec_norm(n_raw)

    sin_bd = math.sin(math.radians(107.0))
    cos_bd = math.cos(math.radians(107.0))

    best_candidate = None
    for sign in (1.0, -1.0):
        atk_dir = _vec_norm((
            plane_n[0] * sign * sin_bd + u_co[0] * cos_bd,
            plane_n[1] * sign * sin_bd + u_co[1] * cos_bd,
            plane_n[2] * sign * sin_bd + u_co[2] * cos_bd,
        ))
        start_target = (c_xyz[0] + atk_dir[0] * 3.4, c_xyz[1] + atk_dir[1] * 3.4, c_xyz[2] + atk_dir[2] * 3.4)
        end_target = (c_xyz[0] + atk_dir[0] * 1.48, c_xyz[1] + atk_dir[1] * 1.48, c_xyz[2] + atk_dir[2] * 1.48)
        nu_delta = _vec_sub(end_target, start_target)

        cand_atoms = copy.deepcopy(r_atoms)
        cand_bonds = copy.deepcopy(bonds)
        nu_idx, reag_ids, nu_sym, nu_fc = _append_reagent(
            cand_atoms, cand_bonds, reagent, start_target, away_dir=atk_dir
        )
        if nu_fc > 0:
            raise ValueError(f"'{reagent}' is an electrophile (formal charge +{nu_fc}), not a nucleophile for AdN.")

        ts_atoms = [
            {**a, "x": a["x"] + nu_delta[0], "y": a["y"] + nu_delta[1], "z": a["z"] + nu_delta[2]}
            if a["id"] in reag_ids else a
            for a in cand_atoms
        ]
        clash = _compute_steric_clash(ts_atoms, reag_ids, ignore_ids={c_idx, o_carb})
        if best_candidate is None or clash < best_candidate[0]:
            best_candidate = (clash, cand_atoms, cand_bonds, nu_idx, reag_ids, nu_sym, nu_fc, nu_delta, atk_dir)

    clash, r_atoms, bonds, nu_idx, reag_ids, nu_sym, nu_fc, nu_delta, atk_dir = best_candidate

    pyram_ids = _collect_substituent_ids(mol, c_idx, o_carb) | {o_carb}
    push_dir = (-atk_dir[0], -atk_dir[1], -atk_dir[2])
    p_atoms = []
    for a in r_atoms:
        x, y, z = a["x"], a["y"], a["z"]
        if a["id"] in reag_ids:
            x, y, z = x + nu_delta[0], y + nu_delta[1], z + nu_delta[2]
        elif a["id"] in pyram_ids:
            x += push_dir[0] * 0.32
            y += push_dir[1] * 0.32
            z += push_dir[2] * 0.32
        p_atoms.append({**a, "x": round(x, 4), "y": round(y, 4), "z": round(z, 4)})

    breaking_bonds = [[c_idx, o_carb]]
    product_note = (
        "Intermediate: Tetrahedral Alkoxide (acyl deriv. — next step eliminates leaving group)"
        if is_acyl
        else "Intermediate: Tetrahedral Alkoxide (C–O⁻)"
    )

    return {
        "type": "adn",
        "reactants": r_atoms,
        "products": p_atoms,
        "stages": [r_atoms, p_atoms],
        "bonds": bonds,
        "breaking_bond": breaking_bonds[0],
        "breaking_bonds": breaking_bonds,
        "forming_bond": [nu_idx, c_idx],
        "bond_order_track": {
            f"{min(c_idx, o_carb)}-{max(c_idx, o_carb)}": [2.0, 1.5, 1.0],
        },
        "target_atom": c_idx,
        "orbital": {"atom": c_idx, "axis": list(atk_dir), "type": "pi_star"},
        "electron_transfers": [
            {"from": nu_idx, "to": c_idx, "count": 2},
            {"from": c_idx, "to": o_carb, "count": 2},
        ],
        "charge_track": {
            str(nu_idx): _nu_charge_track(nu_fc, r_atoms[nu_idx]["charge"]),
            str(c_idx): [max(0.2, r_atoms[c_idx]["charge"]), 0.15, 0.08],
            str(o_carb): [min(-0.2, r_atoms[o_carb]["charge"]), -0.6, -1.0],
        },
        "energy_profile": _compute_energy_profile(
            r_atoms, p_atoms, breaking_bonds, [nu_idx, c_idx], sub_mol=mol
        ),
        "reactant_label": f"Reactants: {smiles} (C=O) + {reagent}",
        "ts_label": f"Bürgi–Dunitz Attack by {nu_sym} (~107°, clash: {clash:.2f})",
        "product_label": product_note,
    }


def _find_cc_double_bond(mol):
    """Returns (c_more_sub, c_less_sub) for Markovnikov electrophilic addition."""
    for bond in mol.GetBonds():
        if bond.GetBondTypeAsDouble() == 2.0:
            a1, a2 = bond.GetBeginAtom(), bond.GetEndAtom()
            if a1.GetSymbol() == "C" and a2.GetSymbol() == "C":
                c1_deg = sum(1 for n in a1.GetNeighbors() if n.GetSymbol() == "C")
                c2_deg = sum(1 for n in a2.GetNeighbors() if n.GetSymbol() == "C")
                if c1_deg >= c2_deg:
                    return a1.GetIdx(), a2.GetIdx()
                return a2.GetIdx(), a1.GetIdx()
    return None, None


def build_ade_reaction(smiles: str = "CC=C", reagent: str = "Br") -> dict:
    """Electrophilic Addition (AdE / EAR) of H-X across an alkene (Markovnikov)."""
    mol, conf, r_atoms, bonds = _mol_to_atoms_bonds(smiles)
    c_pos_idx, c_h_idx = _find_cc_double_bond(mol)
    if c_pos_idx is None:
        raise ValueError("No C=C double bond found for Electrophilic Addition (try CC=C).")

    c_pos_p = conf.GetAtomPosition(c_pos_idx)
    c_h_p = conf.GetAtomPosition(c_h_idx)
    c_pos_xyz = (c_pos_p.x, c_pos_p.y, c_pos_p.z)
    c_h_xyz = (c_h_p.x, c_h_p.y, c_h_p.z)

    v_cc = _vec_sub(c_pos_xyz, c_h_xyz)
    nbr = next((n.GetIdx() for n in mol.GetAtomWithIdx(c_h_idx).GetNeighbors() if n.GetIdx() != c_pos_idx), None)
    if nbr is not None:
        np_pos = conf.GetAtomPosition(nbr)
        n_raw = _vec_cross(v_cc, _vec_sub((np_pos.x, np_pos.y, np_pos.z), c_h_xyz))
    else:
        n_raw = _vec_cross(v_cc, (0.0, 0.0, 1.0))
    if _vec_dot(n_raw, n_raw) < 1e-6:
        n_raw = _vec_cross(v_cc, (1.0, 0.0, 0.0))
    nx, ny, nz = _vec_norm(n_raw)

    h_start = (c_h_xyz[0] + nx * 2.8, c_h_xyz[1] + ny * 2.8, c_h_xyz[2] + nz * 2.8)
    h_end = (c_h_xyz[0] + nx * 1.09, c_h_xyz[1] + ny * 1.09, c_h_xyz[2] + nz * 1.09)

    reag_smiles = reagent if reagent.startswith("[") else (f"H{reagent}" if reagent in HALOGENS else reagent)
    x_idx, reag_ids, x_sym, _ = _append_reagent(
        r_atoms, bonds, reag_smiles, h_start, away_dir=(nx, ny, nz)
    )
    h_reag_idx = next((a["id"] for a in r_atoms if a["id"] in reag_ids and a["symbol"] == "H"), x_idx)

    h_delta = _vec_sub(h_end, (r_atoms[h_reag_idx]["x"], r_atoms[h_reag_idx]["y"], r_atoms[h_reag_idx]["z"]))
    x_mid_target = (c_pos_xyz[0] + nx * 3.4, c_pos_xyz[1] + ny * 3.4, c_pos_xyz[2] + nz * 3.4)
    x_end_target = (c_pos_xyz[0] + nx * 1.94, c_pos_xyz[1] + ny * 1.94, c_pos_xyz[2] + nz * 1.94)

    i_atoms = []
    for a in r_atoms:
        x, y, z = a["x"], a["y"], a["z"]
        if a["id"] == h_reag_idx:
            x, y, z = x + h_delta[0], y + h_delta[1], z + h_delta[2]
        elif a["id"] == x_idx:
            x, y, z = x_mid_target
        i_atoms.append({**a, "x": round(x, 4), "y": round(y, 4), "z": round(z, 4)})

    p_atoms = []
    for a in i_atoms:
        x, y, z = a["x"], a["y"], a["z"]
        if a["id"] == x_idx:
            x, y, z = x_end_target
        p_atoms.append({**a, "x": round(x, 4), "y": round(y, 4), "z": round(z, 4)})

    bond_key = f"{min(c_pos_idx, c_h_idx)}-{max(c_pos_idx, c_h_idx)}"
    breaking_bonds = [[h_reag_idx, x_idx]] if h_reag_idx != x_idx else []

    return {
        "type": "ade",
        "reactants": r_atoms,
        "intermediate": i_atoms,
        "products": p_atoms,
        "stages": [r_atoms, i_atoms, p_atoms],
        "bonds": bonds,
        "breaking_bond": breaking_bonds[0] if breaking_bonds else [c_pos_idx, c_h_idx],
        "breaking_bonds": breaking_bonds,
        "forming_bond": [x_idx, c_pos_idx],
        "bond_order_track": {bond_key: [2.0, 1.0, 1.0]},
        "target_atom": c_pos_idx,
        "orbital": {"atom": c_pos_idx, "axis": [nx, ny, nz], "type": "empty_p"},
        "electron_transfers": [
            {"from": c_h_idx, "to": h_reag_idx, "start_t": 0.0, "end_t": 0.45, "count": 2},
            {"from": x_idx, "to": c_pos_idx, "start_t": 0.55, "end_t": 0.95, "count": 2},
        ],
        "charge_track": {
            str(c_pos_idx): [r_atoms[c_pos_idx]["charge"], 1.0, 0.08],
            str(x_idx): [r_atoms[x_idx]["charge"], -1.0, -0.15],
        },
        "energy_profile": _compute_energy_profile(
            r_atoms, p_atoms, breaking_bonds, [x_idx, c_pos_idx], i_atoms=i_atoms, sub_mol=mol
        ),
        "reactant_label": f"Step 1: {smiles} (π bond) attacks {reag_smiles}",
        "ts_label": f"Intermediate: More-substituted Carbocation (C⁺) + {x_sym}⁻ (Markovnikov)",
        "product_label": f"Step 2: {x_sym}⁻ attacks C⁺ → Markovnikov Product",
    }


def _select_sear_carbon(mol, r_atoms):
    """Picks the aromatic C-H with the most negative Gasteiger charge (highest electron density)."""
    ring_info = mol.GetRingInfo()
    arom_ring = None
    for r in ring_info.AtomRings():
        if len(r) == 6 and all(mol.GetAtomWithIdx(i).GetIsAromatic() for i in r):
            arom_ring = list(r)
            break
    if arom_ring is None:
        return None, None, [], "aromatic C–H"

    candidates = []
    for pos, idx in enumerate(arom_ring):
        h_idx = next((n.GetIdx() for n in mol.GetAtomWithIdx(idx).GetNeighbors() if n.GetSymbol() == "H"), None)
        if h_idx is None:
            continue
        candidates.append((r_atoms[idx]["charge"], pos, idx, h_idx))

    if not candidates:
        return None, None, [], "none"
    candidates.sort(key=lambda x: x[0])
    q_best, attacked_pos, c_idx, h_idx = candidates[0]
    deloc_ids = [arom_ring[(attacked_pos + d) % 6] for d in (1, 3, 5)]
    return c_idx, h_idx, deloc_ids, f"highest e⁻ density (δ={q_best:+.3f})"


def build_sear_reaction(smiles: str = "c1ccccc1", reagent: str = "[NO2+]") -> dict:
    mol, conf, r_atoms, bonds = _mol_to_atoms_bonds(smiles)
    c_idx, h_idx, deloc_ids, reason = _select_sear_carbon(mol, r_atoms)
    if c_idx is None:
        raise ValueError("No aromatic C–H bond found for SEAr (try c1ccccc1).")

    c_p = conf.GetAtomPosition(c_idx)
    ring_neighbors = [n.GetIdx() for n in mol.GetAtomWithIdx(c_idx).GetNeighbors() if n.GetIsAromatic()]
    p1 = conf.GetAtomPosition(ring_neighbors[0])
    p2 = conf.GetAtomPosition(ring_neighbors[1])
    v1 = _vec_sub((p1.x, p1.y, p1.z), (c_p.x, c_p.y, c_p.z))
    v2 = _vec_sub((p2.x, p2.y, p2.z), (c_p.x, c_p.y, c_p.z))
    nx, ny, nz = _vec_norm(_vec_cross(v1, v2))

    h_p = conf.GetAtomPosition(h_idx)
    rx, ry, rz = _vec_norm(_vec_sub((h_p.x, h_p.y, h_p.z), (c_p.x, c_p.y, c_p.z)))

    e_start = (c_p.x + nx * 3.2, c_p.y + ny * 3.2, c_p.z + nz * 3.2)
    e_mid = (c_p.x + nx * 1.45 + rx * 0.45, c_p.y + ny * 1.45 + ry * 0.45, c_p.z + nz * 1.45 + rz * 0.45)
    e_end = (c_p.x + rx * 1.48, c_p.y + ry * 1.48, c_p.z + rz * 1.48)

    d_mid = _vec_sub(e_mid, e_start)
    d_end = _vec_sub(e_end, e_start)

    e_idx, e_ids, e_sym, e_fc = _append_reagent(
        r_atoms, bonds, reagent, e_start, away_dir=(nx, ny, nz), prefer_positive=True
    )
    if e_fc <= 0:
        raise ValueError(f"'{reagent}' is not a cationic electrophile (formal charge {e_fc}).")

    i_atoms = []
    for a in r_atoms:
        x, y, z = a["x"], a["y"], a["z"]
        if a["id"] in e_ids:
            x, y, z = x + d_mid[0], y + d_mid[1], z + d_mid[2]
        elif a["id"] == h_idx:
            x, y, z = c_p.x + rx * 0.95 - nx * 0.65, c_p.y + ry * 0.95 - ny * 0.65, c_p.z + rz * 0.95 - nz * 0.65
        i_atoms.append({**a, "x": round(x, 4), "y": round(y, 4), "z": round(z, 4)})

    p_atoms = []
    for a in r_atoms:
        x, y, z = a["x"], a["y"], a["z"]
        if a["id"] in e_ids:
            x, y, z = x + d_end[0], y + d_end[1], z + d_end[2]
        elif a["id"] == h_idx:
            x, y, z = c_p.x + rx * 3.4 - nx * 1.2, c_p.y + ry * 3.4 - ny * 1.2, c_p.z + rz * 3.4 - nz * 1.2
        p_atoms.append({**a, "x": round(x, 4), "y": round(y, 4), "z": round(z, 4)})

    q_h0 = r_atoms[h_idx]["charge"]
    charge_track = {
        str(e_idx): [float(e_fc), 0.0, 0.0],
        str(h_idx): [q_h0, (q_h0 + 1.0) / 2.0, 1.0],
    }
    for d_id in deloc_ids:
        charge_track[str(d_id)] = [r_atoms[d_id]["charge"], 0.33, r_atoms[d_id]["charge"]]

    ring_bond_track = {}
    for b in bonds:
        if b["start"] in deloc_ids or b["end"] in deloc_ids:
            key = f"{min(b['start'], b['end'])}-{max(b['start'], b['end'])}"
            ring_bond_track[key] = [b["order"], 1.5, b["order"]]

    breaking_bonds = [[c_idx, h_idx]]

    return {
        "type": "sear",
        "reactants": r_atoms,
        "intermediate": i_atoms,
        "products": p_atoms,
        "stages": [r_atoms, i_atoms, p_atoms],
        "bonds": bonds,
        "breaking_bond": breaking_bonds[0],
        "breaking_bonds": breaking_bonds,
        "forming_bond": [e_idx, c_idx],
        "bond_order_track": ring_bond_track,
        "target_atom": c_idx,
        "orbital": {"atom": c_idx, "axis": [nx, ny, nz], "type": "pi"},
        "resonance": {
            "deloc_atoms": deloc_ids,
            "avg_charge": 0.33,
            "note": "Arenium σ-complex: +1 charge delocalized over ortho/para positions",
        },
        "electron_transfers": [
            {"from": c_idx, "to": e_idx, "start_t": 0.0, "end_t": 0.5, "count": 2},
            {"from": h_idx, "to": c_idx, "start_t": 0.55, "end_t": 0.80, "count": 2},
        ],
        "charge_track": charge_track,
        "energy_profile": _compute_energy_profile(
            r_atoms, p_atoms, breaking_bonds, [e_idx, c_idx], i_atoms=i_atoms, sub_mol=mol
        ),
        "reactant_label": f"Step 1: {smiles} + {reagent} ({reason})",
        "ts_label": f"Intermediate: Arenium σ-Complex (δ⁺ delocalized) with {e_sym}",
        "product_label": "Step 2: Deprotonation restores aromatic ring + H⁺",
    }


def _classify_reagent_for_alkyl_halide(reagent: str, medium: str = "neutral"):
    """Classifies reagent into (is_bulky, is_strong_base) via classify_reagent."""
    profile = classify_reagent(reagent, medium)
    if not profile["valid"]:
        return False, False
    return profile["is_bulky"], profile["is_strong_base"]


def _attach_medium_metadata(res: dict, medium: str) -> dict:
    res["medium"] = medium
    res["medium_note"] = MEDIUM_NOTES.get(medium, f"Medium: {medium}")
    return res


def build_reaction(rxn_type: str, smiles: str, reagent: str = "[OH-]", medium: str = "neutral") -> dict:
    rxn_type = rxn_type.lower()
    medium = medium.lower()

    reag_profile = classify_reagent(reagent, medium)
    if not reag_profile["valid"]:
        raise ValueError(reag_profile["error"])

    # Use stripped active ion for 3D geometry & steric checks; keep `reagent` for UI labels
    active_reagent = reag_profile["active_smiles"]

    if rxn_type == "auto":
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            raise ValueError("Invalid substrate SMILES.")

        if reag_profile["is_metal_reducer"]:
            is_vicinal = mol.HasSubstructMatch(Chem.MolFromSmarts("[C]([F,Cl,Br,I])-[C]([F,Cl,Br,I])"))
            if is_vicinal:
                raise ValueError(
                    f"'{reagent}' with a vicinal dihalide performs reductive debromination (SET), "
                    "which is not yet animated."
                )
            raise ValueError(
                f"'{reagent}' is a metallic reducing agent (electron donor), not a standard "
                "nucleophile/base/electrophile for the built-in mechanisms."
            )

        has_arom = any(a.GetIsAromatic() for a in mol.GetAtoms())
        if has_arom and reag_profile["is_electrophile"]:
            if medium == "basic":
                raise ValueError(
                    "SEAr with cationic electrophiles requires acidic/Lewis-acidic conditions, not a basic medium."
                )
            res = build_sear_reaction(smiles, active_reagent)
            res["reactant_label"] = res["reactant_label"].replace(active_reagent, reagent, 1)
            return _attach_medium_metadata(res, medium)

        c_idx, _, _ = _find_carbonyl(mol)
        if c_idx is not None and reag_profile["formal_charge"] <= 0:
            if medium == "acidic" and (reag_profile["is_hydride"] or reag_profile["formal_charge"] < 0):
                raise ValueError(
                    f"'{reagent}' is quenched/decomposed in acidic medium. Switch to neutral or "
                    "basic medium for anionic nucleophilic addition."
                )
            res = build_adn_reaction(smiles, active_reagent)
            res["reactant_label"] = res["reactant_label"].replace(active_reagent, reagent, 1)
            return _attach_medium_metadata(res, medium)

        cc_pos, _ = _find_cc_double_bond(mol)
        if cc_pos is not None and reag_profile["formal_charge"] >= 0:
            res = build_ade_reaction(smiles, active_reagent)
            res["reactant_label"] = res["reactant_label"].replace(active_reagent, reagent, 1)
            return _attach_medium_metadata(res, medium)

        lg_idx, c_alpha = _find_cx_bond(mol)
        if lg_idx is not None:
            deg = sum(1 for n in mol.GetAtomWithIdx(c_alpha).GetNeighbors() if n.GetSymbol() == "C")
            is_bulky = reag_profile["is_bulky"]
            is_strong_base = reag_profile["is_strong_base"]
            if deg == 0:
                res = build_sn2_reaction(smiles, active_reagent)
            elif is_bulky:
                res = build_e2_reaction(smiles, active_reagent)
            elif deg == 3:
                if is_strong_base:
                    res = build_e2_reaction(smiles, active_reagent)
                else:
                    res = build_sn1_reaction(smiles, active_reagent)
                    res["competing"] = "E1"
            elif deg == 2:
                if is_strong_base:
                    res = build_e2_reaction(smiles, active_reagent)
                    res["competing"] = "SN2"
                elif medium == "polar_protic":
                    res = build_sn1_reaction(smiles, active_reagent)
                    res["competing"] = "E1"
                else:
                    res = build_sn2_reaction(smiles, active_reagent)
            else:
                res = build_sn2_reaction(smiles, active_reagent)
                if is_strong_base:
                    res["competing"] = "E2"
            res["reactant_label"] = res["reactant_label"].replace(active_reagent, reagent, 1)
            return _attach_medium_metadata(res, medium)

        res = build_sn2_reaction(smiles, active_reagent)
        res["reactant_label"] = res["reactant_label"].replace(active_reagent, reagent, 1)
        return _attach_medium_metadata(res, medium)

    # Gate manually selected mechanisms before building 3D coordinates
    check = validate_mechanism(smiles, reagent, rxn_type, medium)
    if not check["ok"]:
        raise ValueError(check["reason"])

    if rxn_type == "sn2":
        res = build_sn2_reaction(smiles, active_reagent)
    elif rxn_type == "sn1":
        res = build_sn1_reaction(smiles, active_reagent)
    elif rxn_type == "e2":
        res = build_e2_reaction(smiles, active_reagent)
    elif rxn_type == "e1":
        res = build_e1_reaction(smiles, active_reagent)
    elif rxn_type == "adn":
        res = build_adn_reaction(smiles, active_reagent)
    elif rxn_type in ("ade", "ear"):
        res = build_ade_reaction(smiles, active_reagent)
    elif rxn_type == "sear":
        res = build_sear_reaction(smiles, active_reagent)
    else:
        raise ValueError(f"Unsupported reaction type: {rxn_type}")

    res["reactant_label"] = res["reactant_label"].replace(active_reagent, reagent, 1)
    return _attach_medium_metadata(res, medium)
