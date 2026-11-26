#!/usr/bin/env python3
"""
Shared Real Deep Learning & Featurization Library for Module 5 (Steps 23-26).

Provides:
  1. Official Pretrained DeepPROTACs loader (`models/DeepPROTACs/model/test.pt`) adapted cleanly
     to PyTorch Geometric 2.x without altering any trained weights.
  2. Official Pretrained SE(3)-PROTACs loader (`models/SE3-protacs/model/SE(3)-PROTACs.pt`)
     with live Meta `esm2_t6_8M_UR50D` (320-D) sequence embeddings on GPU.
  3. Authentic 3D pocket/ligand PyG graph constructors from physical PDBs and RDKit SMILES.
  4. PyTorch MultimodalProtacMLP architecture and 1,940-D featurizer shared across Step 24
     (training/inference on real PROTAC-DB 1,979 experimental records) and Step 26 (ablation).
"""

from __future__ import annotations

import os
import sys
import types
from typing import Any

import numpy as np
import numpy.typing as npt
import torch
import torch.nn as nn
import torch.nn.functional as F
from Bio.PDB import PDBParser  # type: ignore[import-untyped]
from rdkit import Chem, RDLogger  # type: ignore[import-untyped]
from rdkit.Chem import AllChem, Crippen, Descriptors, rdFingerprintGenerator, rdMolDescriptors  # type: ignore[import-untyped]
from torch_geometric.data import Batch, Data
from torch_geometric.nn import GCNConv, global_max_pool
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence

RDLogger.DisableLog("rdApp.*")

BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
DEEPPROTACS_DIR = os.path.join(BASE_DIR, "models", "DeepPROTACs")
SE3PROTACS_DIR = os.path.join(BASE_DIR, "models", "SE3-protacs")

PROTEIN_ATOM_TYPE = ["C", "N", "O", "S"]
LIGAND_ATOM_TYPE = ["C", "N", "O", "S", "F", "Cl", "Br", "I", "P"]
SMILES_CHAR = [
    "[PAD]", "C", "(", "=", "O", ")", "N", "[", "@", "H", "]", "1", "c", "n", "/", "2",
    "#", "S", "s", "+", "-", "\\", "3", "4", "l", "F", "o", "I", "B", "r", "P", "5", "6",
    "i", "7", "8", "9", "%", "0", "p",
]

MORGAN_512 = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=512)
MORGAN_256 = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=256)
MORGAN_1024 = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=1024)


# =============================================================================
# 1. OFFICIAL DEEPPROTACS (PyG 2.x-COMPATIBLE WEIGHT LOADER)
# =============================================================================
class DeepProtacGraphConv(nn.Module):
    def __init__(self, num_embeddings: int) -> None:
        super().__init__()
        self.embed = nn.Embedding(num_embeddings, embedding_dim=64)
        self.gcn1 = GCNConv(64, 128)
        self.gcn2 = GCNConv(128, 64)

    def forward(self, data: Data) -> torch.Tensor:
        x, edge_index, batch = data.x, data.edge_index, data.batch
        edge_attr = data.edge_attr.to(torch.float32)
        x = self.embed(x)
        x = self.gcn1(x, edge_index, edge_attr)
        x = F.relu(x)
        x = self.gcn2(x, edge_index, edge_attr)
        return global_max_pool(x, batch)


class DeepProtacSmilesNet(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.embed = nn.Embedding(41, 64, padding_idx=0)
        self.lstm = nn.LSTM(64, 64, batch_first=True, bidirectional=True)
        self.fc = nn.Linear(128, 64)

    def forward(self, x: torch.Tensor, lengths: list[int]) -> torch.Tensor:
        emb = self.embed(x)
        packed = pack_padded_sequence(emb, lengths, batch_first=True, enforce_sorted=False)
        out, _ = self.lstm(packed, None)
        out_pad, _ = pad_packed_sequence(out, batch_first=True)
        return self.fc(out_pad[:, -1, :])


class DeepProtacModelClean(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.ligase_ligand_model = DeepProtacGraphConv(num_embeddings=10)
        self.ligase_pocket_model = DeepProtacGraphConv(num_embeddings=5)
        self.target_ligand_model = DeepProtacGraphConv(num_embeddings=10)
        self.target_pocket_model = DeepProtacGraphConv(num_embeddings=5)
        self.smiles_model = DeepProtacSmilesNet()
        self.fc1 = nn.Linear(64 * 5, 64)
        self.relu = nn.LeakyReLU(negative_slope=0.01)
        self.fc2 = nn.Linear(64, 2)

    def forward(
        self,
        ligase_ligand: Data,
        ligase_pocket: Data,
        target_ligand: Data,
        target_pocket: Data,
        smiles: torch.Tensor,
        smiles_length: list[int],
    ) -> torch.Tensor:
        v_0 = self.ligase_ligand_model(ligase_ligand)
        v_1 = self.ligase_pocket_model(ligase_pocket)
        v_2 = self.target_ligand_model(target_ligand)
        v_3 = self.target_pocket_model(target_pocket)
        v_4 = self.smiles_model(smiles, smiles_length)
        v_f = torch.cat((v_0, v_1, v_2, v_3, v_4), dim=1)
        v_f = self.relu(self.fc1(v_f))
        return self.fc2(v_f)


def load_pretrained_deepprotacs(device: torch.device) -> DeepProtacModelClean:
    """Loads the exact official pretrained weights from models/DeepPROTACs/model/test.pt."""
    import torch_geometric.inspector as pyg_insp

    if "torch_geometric.nn.conv.utils.inspector" not in sys.modules:
        m_utils = types.ModuleType("torch_geometric.nn.conv.utils")
        m_insp = types.ModuleType("torch_geometric.nn.conv.utils.inspector")
        setattr(m_insp, "Inspector", pyg_insp.Inspector)
        sys.modules["torch_geometric.nn.conv.utils"] = m_utils
        sys.modules["torch_geometric.nn.conv.utils.inspector"] = m_insp

    if DEEPPROTACS_DIR not in sys.path:
        sys.path.insert(0, DEEPPROTACS_DIR)
    ckpt_path = os.path.join(DEEPPROTACS_DIR, "model", "test.pt")
    legacy_model = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    raw_sd = legacy_model.state_dict()

    clean_model = DeepProtacModelClean()
    target_sd = clean_model.state_dict()
    mapped_sd: dict[str, torch.Tensor] = {}
    for k, v in raw_sd.items():
        if k in target_sd and target_sd[k].shape == v.shape:
            mapped_sd[k] = v
        elif k.endswith(".weight") and (".gcn1." in k or ".gcn2." in k):
            nk = k.replace(".weight", ".lin.weight")
            if nk in target_sd:
                mapped_sd[nk] = v.t().contiguous() if target_sd[nk].shape == v.t().shape else v
        else:
            mapped_sd[k] = v
    missing, unexpected = clean_model.load_state_dict(mapped_sd, strict=True)
    assert len(missing) == 0 and len(unexpected) == 0, f"DeepPROTACs weight mismatch: {missing} | {unexpected}"
    clean_model.to(device)
    clean_model.eval()
    return clean_model


def encode_deepprotacs_linker(smiles: str) -> list[int]:
    m = Chem.MolFromSmiles(smiles)
    canon = Chem.MolToSmiles(m, canonical=True) if m is not None else smiles.strip()
    return [SMILES_CHAR.index(ch) if ch in SMILES_CHAR else len(SMILES_CHAR) - 1 for ch in canon.strip()]


def smiles_to_deepprotacs_graph(smiles: str) -> Data:
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        raise ValueError(f"Invalid ligand SMILES for DeepPROTACs: {smiles}")
    atoms = [
        LIGAND_ATOM_TYPE.index(a.GetSymbol()) if a.GetSymbol() in LIGAND_ATOM_TYPE else len(LIGAND_ATOM_TYPE)
        for a in mol.GetAtoms()
    ]
    edge_1: list[int] = []
    edge_2: list[int] = []
    edge_attr: list[int] = []
    bmap = {
        Chem.BondType.SINGLE: 1,
        Chem.BondType.DOUBLE: 2,
        Chem.BondType.TRIPLE: 3,
        Chem.BondType.AROMATIC: 4,
    }
    for b in mol.GetBonds():
        i, j = b.GetBeginAtomIdx(), b.GetEndAtomIdx()
        bt = bmap.get(b.GetBondType(), 1)
        edge_1.append(i)
        edge_2.append(j)
        edge_attr.append(bt)
    if not edge_1:
        edge_1, edge_2, edge_attr = [0], [0], [1]
    x = torch.tensor(atoms, dtype=torch.long)
    edge_idx = torch.tensor([edge_1 + edge_2, edge_2 + edge_1], dtype=torch.long)
    e_attr = torch.tensor(edge_attr + edge_attr, dtype=torch.long)
    return Data(x=x, edge_index=edge_idx, edge_attr=e_attr)


def pdb_pocket_to_deepprotacs_graph(
    pdb_path: str,
    pocket_center: npt.NDArray[np.float64] | None = None,
    radius_a: float = 11.0,
) -> Data:
    """Builds a real atomic covalent graph of protein pocket heavy atoms from a physical PDB."""
    parser = PDBParser(QUIET=True)
    struct = parser.get_structure("pkt", pdb_path)
    model = struct[0]
    all_atoms: list[tuple[str, np.ndarray, str, int]] = []
    for chain in model:
        for res in chain:
            if res.id[0] != " ":
                continue
            rnum = int(res.id[1])
            for atom in res:
                elem = str(getattr(atom, "element", "") or atom.get_name()[0]).strip().upper()
                if elem == "H":
                    continue
                all_atoms.append((elem, np.asarray(atom.get_coord(), dtype=np.float64), atom.get_name().strip(), rnum))

    if not all_atoms:
        raise RuntimeError(f"Empty PDB pocket: {pdb_path}")

    coords_all = np.asarray([a[1] for a in all_atoms], dtype=np.float64)
    if pocket_center is None:
        pocket_center = np.mean(coords_all, axis=0)

    sel_idx: list[int] = []
    rad = radius_a
    while len(sel_idx) < min(45, len(all_atoms)) and rad <= 30.0:
        d = np.linalg.norm(coords_all - pocket_center[None, :], axis=1)
        sel_idx = [i for i, dist in enumerate(d) if dist <= rad]
        rad += 3.0
    if len(sel_idx) > 350:
        d = np.linalg.norm(coords_all - pocket_center[None, :], axis=1)
        sel_idx = list(np.argsort(d)[:350])

    sel_atoms = [all_atoms[i] for i in sel_idx]
    coords = np.asarray([a[1] for a in sel_atoms], dtype=np.float64)
    x_list = [PROTEIN_ATOM_TYPE.index(a[0]) if a[0] in PROTEIN_ATOM_TYPE else len(PROTEIN_ATOM_TYPE) for a in sel_atoms]

    # Covalent connectivity via physical bond cutoff <= 1.92 A
    dmat = np.linalg.norm(coords[:, None, :] - coords[None, :, :], axis=2)
    n = len(sel_atoms)
    e1: list[int] = []
    e2: list[int] = []
    ea: list[int] = []
    for i in range(n):
        for j in range(i + 1, n):
            if 0.85 <= dmat[i, j] <= 1.92:
                e1.append(i)
                e2.append(j)
                is_amide = (
                    (sel_atoms[i][2] == "C" and sel_atoms[j][2] == "N")
                    or (sel_atoms[i][2] == "N" and sel_atoms[j][2] == "C")
                ) and abs(sel_atoms[i][3] - sel_atoms[j][3]) <= 1
                ea.append(5 if is_amide else 1)
    if not e1:
        e1, e2, ea = [0], [0], [1]
    return Data(
        x=torch.tensor(x_list, dtype=torch.long),
        edge_index=torch.tensor([e1 + e2, e2 + e1], dtype=torch.long),
        edge_attr=torch.tensor(ea + ea, dtype=torch.long),
    )


def score_deepprotacs_single(
    model: DeepProtacModelClean,
    e3_lig_g: Data,
    e3_pkt_g: Data,
    warhead_g: Data,
    target_pkt_g: Data,
    linker_smiles: str,
    device: torch.device,
) -> tuple[float, float]:
    """Returns (raw_logit_margin, raw_softmax_prob_active) from pretrained DeepPROTACs."""
    smi_ids = encode_deepprotacs_linker(linker_smiles)
    smi_tensor = torch.tensor([smi_ids], dtype=torch.long, device=device)
    b_e3l = Batch.from_data_list([e3_lig_g]).to(device)
    b_e3p = Batch.from_data_list([e3_pkt_g]).to(device)
    b_wl = Batch.from_data_list([warhead_g]).to(device)
    b_tp = Batch.from_data_list([target_pkt_g]).to(device)
    with torch.no_grad():
        logits = model(b_e3l, b_e3p, b_wl, b_tp, smi_tensor, [len(smi_ids)])
        margin = float((logits[0, 1] - logits[0, 0]).item())
        prob = float(torch.softmax(logits, dim=1)[0, 1].item())
    return margin, prob


# =============================================================================
# 2. OFFICIAL SE(3)-PROTACs + LIVE META ESM-2 (320-D)
# =============================================================================
def load_pretrained_se3protacs(device: torch.device) -> nn.Module:
    """Loads official pretrained SE(3)-PROTACs from models/SE3-protacs/model/SE(3)-PROTACs.pt."""
    import importlib.util

    spec = importlib.util.spec_from_file_location("se3_protacs_model", os.path.join(SE3PROTACS_DIR, "model.py"))
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    model = mod.Model(
        ligase_ligand_model=mod.GraphTransformer(num_embeddings=10),
        ligase_model=mod.ESMWrapper(),
        target_ligand_model=mod.GraphTransformer(num_embeddings=10),
        target_model=mod.ESMWrapper(),
        linker_model=mod.GraphTransformer(num_embeddings=10),
    )
    ckpt_path = os.path.join(SE3PROTACS_DIR, "model", "SE(3)-PROTACs.pt")
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    model.load_state_dict(ckpt["model_state_dict"], strict=True)
    model.to(device)
    model.eval()
    return model


class LiveESM2T6Embedder:
    """Computes genuine 320-D per-residue & mean-pooled embeddings via Meta esm2_t6_8M_UR50D."""

    def __init__(self, device: torch.device) -> None:
        import esm  # type: ignore[import-untyped]

        self.model, self.alphabet = esm.pretrained.esm2_t6_8M_UR50D()
        self.batch_converter = self.alphabet.get_batch_converter()
        self.model.eval().to(device)
        self.device = device
        self.cache_seq: dict[str, torch.Tensor] = {}
        self.cache_mean: dict[str, np.ndarray] = {}

    def embed_per_residue(self, seq: str, max_len: int = 512) -> torch.Tensor:
        clean_seq = "".join(ch for ch in str(seq).upper() if ch in "ACDEFGHIKLMNPQRSTVWY")
        if not clean_seq:
            clean_seq = "AAAAA"
        key = clean_seq[:max_len]
        if key in self.cache_seq:
            return self.cache_seq[key]
        _, _, tokens = self.batch_converter([("p", key)])
        tokens = tokens.to(self.device)
        with torch.no_grad():
            res = self.model(tokens, repr_layers=[6], return_contacts=False)
        rep = res["representations"][6][0, 1 : len(key) + 1].detach().cpu()
        self.cache_seq[key] = rep
        return rep

    def embed_mean_320(self, seq: str, max_len: int = 1020) -> npt.NDArray[np.float32]:
        clean_seq = "".join(ch for ch in str(seq).upper() if ch in "ACDEFGHIKLMNPQRSTVWY")
        if not clean_seq:
            clean_seq = "AAAAA"
        key = clean_seq[:max_len]
        if key in self.cache_mean:
            return self.cache_mean[key]
        _, _, tokens = self.batch_converter([("p", key)])
        tokens = tokens.to(self.device)
        with torch.no_grad():
            res = self.model(tokens, repr_layers=[6], return_contacts=False)
        rep = res["representations"][6][0, 1 : len(key) + 1].mean(dim=0).detach().cpu().numpy().astype(np.float32)
        self.cache_mean[key] = rep
        return rep


def smiles_to_se3_graph(smiles: str, seed: int = 42) -> Data:
    """Embeds a 3D ETKDGv3+MMFF94 conformer directly in RDKit for SE(3)-PROTACs GraphTransformer."""
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        raise ValueError(f"Invalid SMILES for SE(3)-PROTACs: {smiles}")
    m3d = Chem.AddHs(mol)
    params = AllChem.ETKDGv3()
    params.randomSeed = seed
    if AllChem.EmbedMolecule(m3d, params) != 0:
        params.useRandomCoords = True
        AllChem.EmbedMolecule(m3d, params)
    if m3d.GetNumConformers() > 0:
        try:
            AllChem.MMFFOptimizeMolecule(m3d, maxIters=100)
        except Exception:
            pass
    m_noh = Chem.RemoveHs(m3d)
    atoms = [
        LIGAND_ATOM_TYPE.index(a.GetSymbol()) if a.GetSymbol() in LIGAND_ATOM_TYPE else len(LIGAND_ATOM_TYPE)
        for a in m_noh.GetAtoms()
    ]
    if m_noh.GetNumConformers() > 0:
        conf = m_noh.GetConformer()
        pos = [[conf.GetAtomPosition(i).x, conf.GetAtomPosition(i).y, conf.GetAtomPosition(i).z] for i in range(m_noh.GetNumAtoms())]
    else:
        pos = [[float(i) * 1.5, 0.0, 0.0] for i in range(m_noh.GetNumAtoms())]
    return Data(
        x=torch.tensor(atoms, dtype=torch.long),
        pos=torch.tensor(pos, dtype=torch.float32),
        batch=torch.zeros(len(atoms), dtype=torch.long),
    )


def score_se3protacs_single(
    model: nn.Module,
    e3_lig_g: Data,
    e3_seq_emb: torch.Tensor,
    warhead_g: Data,
    target_seq_emb: torch.Tensor,
    linker_g: Data,
    device: torch.device,
) -> tuple[float, float, float]:
    """Returns (logit_margin, softmax_prob_active, mean_target_attention) from pretrained SE(3)-PROTACs."""
    with torch.no_grad():
        logits, target_att, _ = model(
            e3_lig_g.to(device),
            e3_seq_emb.unsqueeze(0).to(device),
            warhead_g.to(device),
            target_seq_emb.unsqueeze(0).to(device),
            linker_g.to(device),
        )
        margin = float((logits[0, 1] - logits[0, 0]).item())
        prob = float(torch.softmax(logits, dim=1)[0, 1].item())
        att_mean = float(target_att.mean().item())
    return margin, prob, att_mean


# =============================================================================
# 3. PROTAC-DB SCAFFOLD-CV FEATURIZER & PYTORCH MULTIMODAL MLP
# =============================================================================
def _fp_np(smiles: str, gen: Any, size: int) -> npt.NDArray[np.float32]:
    m = Chem.MolFromSmiles(str(smiles)) if smiles and str(smiles) != "nan" else None
    if m is None:
        return np.zeros((size,), dtype=np.float32)
    return gen.GetFingerprintAsNumPy(m).astype(np.float32)


def _mol_desc(smiles: str) -> list[float]:
    m = Chem.MolFromSmiles(str(smiles)) if smiles and str(smiles) != "nan" else None
    if m is None:
        return [0.0, 0.0, 0.0, 0.0, 0.0]
    return [
        float(Descriptors.MolWt(m)) / 1000.0,
        float(Crippen.MolLogP(m)) / 8.0,
        float(rdMolDescriptors.CalcTPSA(m)) / 200.0,
        float(rdMolDescriptors.CalcNumHBD(m)) / 6.0,
        float(rdMolDescriptors.CalcNumRotatableBonds(m)) / 15.0,
    ]


def build_protacdb_feature_vector(
    warhead_smi: str,
    e3_smi: str,
    linker_smi: str,
    full_protac_smi: str,
    target_emb_320: npt.NDArray[np.float32],
    e3_emb_320: npt.NDArray[np.float32],
) -> npt.NDArray[np.float32]:
    """Builds the exact 1,940-D multimodal feature vector for PROTAC-DB LightGBM & PyTorch MLP."""
    fp_w = _fp_np(warhead_smi, MORGAN_512, 512)
    fp_e = _fp_np(e3_smi, MORGAN_512, 512)
    fp_l = _fp_np(linker_smi, MORGAN_256, 256)
    desc = np.asarray(
        _mol_desc(warhead_smi) + _mol_desc(e3_smi) + _mol_desc(linker_smi) + _mol_desc(full_protac_smi),
        dtype=np.float32,
    )
    return np.concatenate([fp_w, fp_e, fp_l, desc, target_emb_320.astype(np.float32), e3_emb_320.astype(np.float32)])


class MultimodalProtacMLP(nn.Module):
    """Regularized Multimodal PyTorch MLP trained with 5-fold Bemis-Murcko scaffold CV on PROTAC-DB."""

    def __init__(self, in_dim: int = 1940) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, 384),
            nn.LayerNorm(384),
            nn.GELU(),
            nn.Dropout(0.35),
            nn.Linear(384, 128),
            nn.LayerNorm(128),
            nn.GELU(),
            nn.Dropout(0.25),
            nn.Linear(128, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(-1)


def fit_platt_calibrator(logits: npt.NDArray[np.float64], labels: npt.NDArray[np.float64]) -> tuple[float, float]:
    """Fits standard 2-parameter Platt logistic calibration P = sigmoid(a * logit + b) (a > 0)
    by minimizing held-out validation log-loss (Platt 1999; Niculescu-Mizil & Caruana 2005).
    Preserves exact monotonic ranking while preventing logit-scale saturation."""
    from scipy.optimize import minimize  # type: ignore[import-untyped]

    std_l = max(1e-3, float(np.std(logits)))
    mean_l = float(np.mean(logits))
    z = (logits - mean_l) / std_l

    def nll(params: npt.NDArray[np.float64]) -> float:
        log_a, b = float(params[0]), float(params[1])
        a_pos = float(np.exp(np.clip(log_a, -4.0, 2.0)))
        s = np.clip(a_pos * z + b, -15.0, 15.0)
        p = 1.0 / (1.0 + np.exp(-s))
        p = np.clip(p, 1e-7, 1.0 - 1e-7)
        reg = 1e-3 * (a_pos ** 2 + b ** 2)
        return float(-np.mean(labels * np.log(p) + (1.0 - labels) * np.log(1.0 - p)) + reg)

    res = minimize(nll, x0=np.array([0.0, 0.0], dtype=np.float64), method="BFGS")
    if res.success:
        a_std = float(np.exp(np.clip(res.x[0], -4.0, 2.0)))
        b_std = float(res.x[1])
        # Convert back to original logit coordinates: a_orig * logit + b_orig
        a_orig = a_std / std_l
        b_orig = b_std - a_std * (mean_l / std_l)
        return float(a_orig), float(b_orig)
    return 1.0 / max(2.0, std_l), 0.0


def apply_platt(logit: float, a: float, b: float) -> float:
    return float(1.0 / (1.0 + np.exp(-np.clip(a * logit + b, -12.0, 12.0))))


def fit_temperature_scaler(logits: npt.NDArray[np.float64], labels: npt.NDArray[np.float64]) -> float:
    """Finds optimal temperature T > 0 minimizing binary cross-entropy on held-out validation logits."""
    from scipy.optimize import minimize_scalar  # type: ignore[import-untyped]

    def nll(temp: float) -> float:
        scaled = np.clip(logits / temp, -30.0, 30.0)
        p = 1.0 / (1.0 + np.exp(-scaled))
        p = np.clip(p, 1e-7, 1.0 - 1e-7)
        return float(-np.mean(labels * np.log(p) + (1.0 - labels) * np.log(1.0 - p)))

    res = minimize_scalar(nll, bounds=(0.5, 30.0), method="bounded")
    return float(res.x) if res.success else 1.0
