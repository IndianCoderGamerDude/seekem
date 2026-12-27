import math
from rdkit import Chem
from rdkit.Chem import AllChem, rdMolTransforms

HALOGENS = {"F", "Cl", "Br", "I"}
OP_DIRECTORS = {"N", "O", "F", "Cl", "Br", "I"}  # Lone-pair donors / halogens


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


def _mol_to_atoms_bonds(smiles: str):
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

    # Keep aromatic flags intact for GetIsAromatic() checks while outputting Kekule bond orders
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


def build_sn2_reaction(smiles: str = "CCBr", reagent: str = "[OH-]") -> dict:
    mol, conf, r_atoms, bonds = _mol_to_atoms_bonds(smiles)
    lg_idx, c_idx = _find_cx_bond(mol)
    if lg_idx is None:
        raise ValueError("No carbon–halogen (C–F/Cl/Br/I) bond found for SN2.")
    c_atom = mol.GetAtomWithIdx(c_idx)
    if c_atom.GetIsAromatic() or c_atom.GetHybridization() != Chem.HybridizationType.SP3:
        raise ValueError(
            f"Aryl/vinyl halides ({c_atom.GetHybridization().name.lower()} carbon) do not undergo SN2—"
            "backside attack is blocked by the double bond/ring. Try an sp³ alkyl halide like CCBr."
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
            f"'{reagent}' is an electrophile (formal charge +{nu_fc}), not a nucleophile. "
            "Try [OH-], [C-]#N, or [NH3] for SN2."
        )

    c_atom = mol.GetAtomWithIdx(c_idx)
    if c_atom.GetIsAromatic() or c_atom.GetHybridization() != Chem.HybridizationType.SP3:
        raise ValueError(
            f"Aryl/vinyl halides ({c_atom.GetHybridization().name.lower()} carbon) do not undergo SN2—"
            "backside attack is blocked by the double bond/ring. Try an sp³ alkyl halide like CCBr."
        )

    invert_ids = {n.GetIdx() for n in mol.GetAtomWithIdx(c_idx).GetNeighbors() if n.GetIdx() != lg_idx}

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
    q_nu0 = -1.0 if nu_fc < 0 else r_atoms[nu_idx]["charge"]
    q_nu1 = 0.0 if nu_fc < 0 else 1.0

    return {
        "reactants": r_atoms,
        "products": p_atoms,
        "bonds": bonds,
        "breaking_bond": [c_idx, lg_idx],
        "forming_bond": [nu_idx, c_idx],
        "target_atom": c_idx,
        "orbital": {"atom": c_idx, "axis": [-ux, -uy, -uz], "type": "sigma_star"},
        "electron_transfers": [
            {"from": nu_idx, "to": c_idx},
            {"from": c_idx, "to": lg_idx},
        ],
        "charge_track": {
            str(nu_idx): [q_nu0, (q_nu0 + q_nu1) / 2, q_nu1],
            str(c_idx): [max(0.08, q_c0), 0.1, max(0.06, q_c0 * 0.7)],
            str(lg_idx): [min(-0.1, q_lg0), -0.55, -1.0],
        },
        "energy_profile": [0.35, 0.42, 0.65, 0.90, 0.96, 0.88, 0.55, 0.28, 0.18],
        "reactant_label": f"Reactants: {smiles} + {reagent}",
        "ts_label": f"Transition State: [{nu_sym} ··· C ··· {lg_sym}]",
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
            "the resulting cation is too unstable. Try a tertiary sp³ halide like CC(C)(C)Br."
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
        raise ValueError(
            f"'{reagent}' is an electrophile (formal charge +{nu_fc}), not a nucleophile. "
            "Try [OH-], [H2O], or [NH3] for SN1."
        )

    flatten_ids = {n.GetIdx() for n in mol.GetAtomWithIdx(c_idx).GetNeighbors() if n.GetIdx() != lg_idx}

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
    q_nu0 = -1.0 if nu_fc < 0 else r_atoms[nu_idx]["charge"]
    q_nu1 = 0.0 if nu_fc < 0 else 1.0

    return {
        "reactants": r_atoms,
        "intermediate": i_atoms,
        "products": p_atoms,
        "bonds": bonds,
        "breaking_bond": [c_idx, lg_idx],
        "forming_bond": [nu_idx, c_idx],
        "target_atom": c_idx,
        "orbital": {"atom": c_idx, "axis": [ux, uy, uz], "type": "empty_p"},
        "electron_transfers": [
            {"from": c_idx, "to": lg_idx, "start_t": 0.0, "end_t": 0.45},
            {"from": nu_idx, "to": c_idx, "start_t": 0.55, "end_t": 0.95},
        ],
        "charge_track": {
            str(nu_idx): [q_nu0, q_nu0, q_nu1],
            str(c_idx): [max(0.1, r_atoms[c_idx]["charge"]), 1.0, 0.08],
            str(lg_idx): [min(-0.1, r_atoms[lg_idx]["charge"]), -1.0, -1.0],
        },
        "energy_profile": [0.30, 0.65, 0.95, 0.78, 0.52, 0.75, 0.68, 0.35, 0.16],
        "reactant_label": f"Step 1: {smiles} (C–{lg_sym} heterolysis)",
        "ts_label": f"Intermediate: Planar sp² Carbocation (C⁺) + {lg_sym}⁻",
        "product_label": f"Step 2: {reagent} attacks C⁺ → Product + {lg_sym}⁻",
    }


def build_e2_reaction(smiles: str = "CCBr", reagent: str = "[OH-]") -> dict:
    mol, conf, r_atoms, bonds = _mol_to_atoms_bonds(smiles)
    lg_idx, c_alpha = _find_cx_bond(mol)
    if lg_idx is None:
        raise ValueError("No C–X bond found for E2.")

    # Prefer the beta-H whose X-C(alpha)-C(beta)-H dihedral is closest to 180° (anti-periplanar)
    best = None
    best_diff = 999.0
    for n in mol.GetAtomWithIdx(c_alpha).GetNeighbors():
        if n.GetSymbol() == "C":
            for h in n.GetNeighbors():
                if h.GetSymbol() == "H":
                    try:
                        dih = abs(rdMolTransforms.GetDihedralDeg(conf, lg_idx, c_alpha, n.GetIdx(), h.GetIdx()))
                        diff = abs(180.0 - dih)
                    except Exception:
                        diff = 90.0
                    if diff < best_diff:
                        best_diff = diff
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

    start_target = (hb_p.x + ux_h * 2.4, hb_p.y + uy_h * 2.4, hb_p.z + uz_h * 2.4)
    away_dir = (ux_h, uy_h, uz_h)
    nu_idx, reag_ids, nu_sym, nu_fc = _append_reagent(r_atoms, bonds, reagent, start_target, away_dir)
    if nu_fc > 0:
        raise ValueError(
            f"'{reagent}' is an electrophile (formal charge +{nu_fc}), not a nucleophile. "
            "Try [OH-], [H2O], or [NH3] for SN1."
        )

    p_atoms = []
    for a in r_atoms:
        x, y, z = a["x"], a["y"], a["z"]
        if a["id"] == lg_idx:
            x, y, z = ca_p.x + ux_x * 3.8, ca_p.y + uy_x * 3.8, ca_p.z + uz_x * 3.8
        elif a["id"] == h_beta:
            x, y, z = hb_p.x + ux_h * 1.4, hb_p.y + uy_h * 1.4, hb_p.z + uz_h * 1.4
        p_atoms.append({**a, "x": round(x, 4), "y": round(y, 4), "z": round(z, 4)})

    lg_sym = mol.GetAtomWithIdx(lg_idx).GetSymbol()
    return {
        "reactants": r_atoms,
        "products": p_atoms,
        "bonds": bonds,
        "breaking_bond": [c_alpha, lg_idx],
        "forming_bond": [nu_idx, h_beta],
        "target_atom": h_beta,
        "orbital": {"atom": c_beta, "axis": [ux_h, uy_h, uz_h], "type": "sigma_star"},
        "electron_transfers": [
            {"from": nu_idx, "to": h_beta},
            {"from": h_beta, "to": c_beta},
            {"from": c_alpha, "to": lg_idx},
        ],
        "charge_track": {
            str(nu_idx): [-1.0 if nu_fc < 0 else -0.2, -0.5, 0.0],
            str(h_beta): [0.08, 0.25, 0.0],
            str(lg_idx): [min(-0.1, r_atoms[lg_idx]["charge"]), -0.55, -1.0],
        },
        "energy_profile": [0.35, 0.48, 0.72, 0.93, 0.98, 0.85, 0.50, 0.26, 0.15],
        "reactant_label": f"Reactants: {smiles} + {reagent} (anti-periplanar ~{int(dih_deg)}°)",
        "ts_label": f"Transition State: [{nu_sym}···H···C=C···{lg_sym}]",
        "product_label": f"Products: Alkene (C=C) + H–{nu_sym} + {lg_sym}⁻",
    }


def build_adn_reaction(smiles: str = "CC=O", reagent: str = "[C-]#N") -> dict:
    mol, conf, r_atoms, bonds = _mol_to_atoms_bonds(smiles)
    c_idx, o_carb = None, None
    for bond in mol.GetBonds():
        if bond.GetBondTypeAsDouble() == 2.0:
            a1, a2 = bond.GetBeginAtom(), bond.GetEndAtom()
            if {a1.GetSymbol(), a2.GetSymbol()} == {"C", "O"}:
                c_idx = a1.GetIdx() if a1.GetSymbol() == "C" else a2.GetIdx()
                o_carb = a2.GetIdx() if a1.GetSymbol() == "C" else a1.GetIdx()
                break
    if c_idx is None:
        raise ValueError("No C=O carbonyl bond found for Nucleophilic Addition.")

    c_p = conf.GetAtomPosition(c_idx)
    o_p = conf.GetAtomPosition(o_carb)
    ux, uy, uz = _vec_norm(_vec_sub((o_p.x, o_p.y, o_p.z), (c_p.x, c_p.y, c_p.z)))

    start_target = (c_p.x - ux * 1.1 + uy * 3.0, c_p.y - uy * 1.1 - ux * 3.0, c_p.z - uz * 1.1)
    end_target = (c_p.x - ux * 0.5 + uy * 1.38, c_p.y - uy * 0.5 - ux * 1.38, c_p.z - uz * 0.5)
    nu_delta = _vec_sub(end_target, start_target)

    away_dir = _vec_norm(_vec_sub(start_target, (c_p.x, c_p.y, c_p.z)))
    nu_idx, reag_ids, nu_sym, nu_fc = _append_reagent(r_atoms, bonds, reagent, start_target, away_dir)
    if nu_fc > 0:
        raise ValueError(
            f"'{reagent}' is an electrophile (formal charge +{nu_fc}), not a nucleophile. "
            "Try [OH-], [H2O], or [NH3] for SN1."
        )

    p_atoms = []
    for a in r_atoms:
        x, y, z = a["x"], a["y"], a["z"]
        if a["id"] in reag_ids:
            x, y, z = x + nu_delta[0], y + nu_delta[1], z + nu_delta[2]
        p_atoms.append({**a, "x": round(x, 4), "y": round(y, 4), "z": round(z, 4)})

    return {
        "reactants": r_atoms,
        "products": p_atoms,
        "bonds": bonds,
        "breaking_bond": [c_idx, o_carb],
        "forming_bond": [nu_idx, c_idx],
        "target_atom": c_idx,
        "orbital": {"atom": c_idx, "axis": list(away_dir), "type": "pi_star"},
        "electron_transfers": [
            {"from": nu_idx, "to": c_idx},
            {"from": c_idx, "to": o_carb},
        ],
        "charge_track": {
            str(nu_idx): [-1.0 if nu_fc < 0 else -0.2, -0.5, 0.0],
            str(c_idx): [max(0.2, r_atoms[c_idx]["charge"]), 0.15, 0.08],
            str(o_carb): [min(-0.2, r_atoms[o_carb]["charge"]), -0.6, -1.0],
        },
        "energy_profile": [0.32, 0.45, 0.70, 0.90, 0.94, 0.80, 0.48, 0.25, 0.14],
        "reactant_label": f"Reactants: {smiles} (C=O) + {reagent}",
        "ts_label": f"Bürgi–Dunitz Attack by {nu_sym} (~107° trajectory)",
        "product_label": "Intermediate: Tetrahedral Alkoxide (C–O⁻)",
    }


def _select_sear_carbon(mol):
    """Picks the most favored aromatic C-H based on ortho/para vs meta directing effects."""
    ring_info = mol.GetRingInfo()
    arom_ring = None
    for r in ring_info.AtomRings():
        if len(r) == 6 and all(mol.GetAtomWithIdx(i).GetIsAromatic() for i in r):
            arom_ring = list(r)
            break
    if arom_ring is None:
        return None, None, [], "aromatic C–H"

    # Find substituent position inside the 6-membered ring
    sub_pos = None
    director_type = "none"
    for pos, idx in enumerate(arom_ring):
        for n in mol.GetAtomWithIdx(idx).GetNeighbors():
            if not n.GetIsAromatic() and n.GetSymbol() != "H":
                sub_pos = pos
                sym = n.GetSymbol()
                if sym in OP_DIRECTORS:
                    director_type = "o/p"
                elif sym == "C" and all(nn.GetSymbol() in ("C", "H") for nn in n.GetNeighbors()):
                    director_type = "o/p"
                else:
                    director_type = "meta"
                break
        if sub_pos is not None:
            break

    # Score candidate C-H sites
    candidates = []
    for pos, idx in enumerate(arom_ring):
        h_idx = next((n.GetIdx() for n in mol.GetAtomWithIdx(idx).GetNeighbors() if n.GetSymbol() == "H"), None)
        if h_idx is None:
            continue
        score = 1
        reason = "unsubstituted benzene"
        if sub_pos is not None:
            dist = min((pos - sub_pos) % 6, (sub_pos - pos) % 6)
            if director_type == "o/p":
                if dist == 3:
                    score, reason = 10, "para-favored (o/p director)"
                elif dist == 1:
                    score, reason = 8, "ortho-favored (o/p director)"
            elif director_type == "meta":
                if dist == 2:
                    score, reason = 10, "meta-favored (meta director)"
        candidates.append((score, pos, idx, h_idx, reason))

    if not candidates:
        return None, None, [], "none"
    candidates.sort(key=lambda x: -x[0])
    _, attacked_pos, c_idx, h_idx, reason = candidates[0]

    # Delocalized (+) carbons in the Wheland intermediate: ortho (dist 1) & para (dist 3) to attacked sp3 C
    deloc_ids = [
        arom_ring[(attacked_pos + d) % 6]
        for d in (1, 3, 5)
    ]
    return c_idx, h_idx, deloc_ids, reason


def build_sear_reaction(smiles: str = "c1ccccc1", reagent: str = "[NO2+]") -> dict:
    mol, conf, r_atoms, bonds = _mol_to_atoms_bonds(smiles)
    c_idx, h_idx, deloc_ids, reason = _select_sear_carbon(mol)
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
        raise ValueError(
            f"'{reagent}' is not a cationic electrophile (formal charge {e_fc}). "
            "Try [NO2+], [Br+], or [Cl+] for SEAr."
        )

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

    # Delocalized +1 charge across the two ortho and one para carbons of the Wheland intermediate
    charge_track = {
        str(e_idx): [float(e_fc), 0.0, 0.0],
        str(h_idx): [0.0, 0.3, 1.0],
    }
    for d_id in deloc_ids:
        charge_track[str(d_id)] = [0.0, 0.35, 0.0]

    return {
        "reactants": r_atoms,
        "intermediate": i_atoms,
        "products": p_atoms,
        "bonds": bonds,
        "breaking_bond": [c_idx, h_idx],
        "forming_bond": [e_idx, c_idx],
        "target_atom": c_idx,
        "orbital": {"atom": c_idx, "axis": [nx, ny, nz], "type": "pi"},
        "electron_transfers": [
            {"from": c_idx, "to": e_idx, "start_t": 0.0, "end_t": 0.5},
            {"from": h_idx, "to": c_idx, "start_t": 0.55, "end_t": 0.80},
        ],
        "charge_track": charge_track,
        "energy_profile": [0.22, 0.58, 0.96, 0.72, 0.48, 0.68, 0.62, 0.30, 0.14],
        "reactant_label": f"Step 1: {smiles} + {reagent} ({reason})",
        "ts_label": f"Intermediate: Arenium σ-Complex (δ⁺ delocalized) with {e_sym}",
        "product_label": f"Step 2: Deprotonation restores aromatic ring + H⁺",
    }


def build_reaction(rxn_type: str, smiles: str, reagent: str = "[OH-]") -> dict:
    rxn_type = rxn_type.lower()
    if rxn_type == "sn2":
        return build_sn2_reaction(smiles, reagent)
    if rxn_type == "sn1":
        return build_sn1_reaction(smiles, reagent)
    if rxn_type == "e2":
        return build_e2_reaction(smiles, reagent)
    if rxn_type == "adn":
        return build_adn_reaction(smiles, reagent)
    if rxn_type == "sear":
        return build_sear_reaction(smiles, reagent)
    raise ValueError(f"Unsupported reaction type: {rxn_type}")
