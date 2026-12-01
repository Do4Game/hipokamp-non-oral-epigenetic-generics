#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
❤️ KIERUNEK #2 (NON-ORAL ANDA v8): POZAJELITOWE, WZIEWNE I OKULISTYCZNE GENERYKI ANDA
=======================================================================================
Skanuje liściowe choroby rzadkie (Orphanet/GARD, children <= 5, 0 zatwierdzonych terapii)
przeciwko aktywnym rynkowym generykom ANDA o podaniu POZAJELITOWYM / WZIEWNYM / OKULISTYCZNYM / MIEJSCOWYM
(z pominięciem bramki wchłaniania jelitowego GI, z zachowaniem pełnego rygoru v8: SIGNOR/DoRothEA, ClinGen,
Drug_Substance_Flag=='Y' pre-launch block, Receptor Resistance, MONDO_0005071 BBB, FAERS LLR, Tier 1/Tier 2).
"""

import csv
import datetime
import json
import resource
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, List, Set, Tuple

import numpy as np
import pyarrow.parquet as pq
import scipy.sparse as sp

PROJECT_ROOT = Path("/home/do4game/Octopus_Project/Octopus_6.0_Sovereign_Final")
sys.path.insert(0, str(PROJECT_ROOT))

from src.memory.octopus_bio_hippocampus import OctopusBioHippocampus, _base_drug_name, _classify_polarity
from scripts.stage4_biomed.run_airgapped_v3_ontology_hubs import DATATYPE_WEIGHTS
from scripts.stage4_biomed.run_orphan_generic_v4_polarity_scan import (
    ALLOWED_DISEASE_PREFIXES,
    NON_DISEASE_KEYWORDS,
    EXCLUDED_ACUTE_LOCAL_DRUGS,
    load_target_tsg_and_oncogenes,
)
from scripts.stage4_biomed.run_orphan_generic_v5_clinical_safety_scan import (
    MAX_ALLOWED_TARGETS,
    CARDIO_OFF_TARGETS,
    CARDIO_FAERS_FLAGS,
    SEIZURE_FAERS_FLAGS,
)
from scripts.stage4_biomed.run_orphan_generic_v6_adme_bbb_scan import load_rdkit_adme_profiles
from scripts.stage4_biomed.run_orphan_generic_v7_ironclad_scan import (
    CONGENITAL_STRUCTURAL_KEYWORDS,
    NEOPLASM_KEYWORDS,
    CNS_DISEASE_KEYWORDS_V7,
    EXPLICIT_GOF_TEXT_SIGNALS,
    EXPLICIT_LOF_TEXT_SIGNALS,
    PARADOXICAL_GENE_DISEASE_PAIRS,
    load_clingen_dosage_map,
    load_significant_faers_map,
    clean_disease_query_terms,
    check_nih_normalized,
    faers_causes_disease,
)
from scripts.stage4_biomed.run_orphan_generic_v8_causal_signor_scan import (
    E3_UBIQUITIN_LIGASES,
    ONCOLOGY_QT_TKIS,
    RECEPTOR_RESISTANCE_KEYWORDS,
    UMBRELLA_NAME_KEYWORDS,
    GERMLINE_GOF_GENES_OVERRIDES,
    MAX_TARGET_DISEASE_CHILDREN,
    load_omnipath_causal_network,
)

OB_DIR = PROJECT_ROOT / "data" / "stage4_biomed" / "fda_orange_book"
OUT_MD = PROJECT_ROOT / "workspace" / "reports" / "stage4_orphan_non_oral_anda_v8_report.md"
OUT_CSV = PROJECT_ROOT / "workspace" / "reports" / "stage4_orphan_non_oral_anda_v8_candidates.csv"
OUT_JSON = PROJECT_ROOT / "workspace" / "reports" / "stage4_orphan_non_oral_anda_v8_candidates.json"

GERMLINE_LOF_SUPPRESSORS = {"CBL", "NF1", "SPRED1", "LZTR1", "PTEN", "TSC1", "TSC2", "RB1"}

# Pomijamy wyłącznie środki czysto diagnostyczne / kontrastowe / znieczulające miejscowo w chirurgii
EXCLUDED_DIAGNOSTIC_SURGICAL = EXCLUDED_ACUTE_LOCAL_DRUGS | {
    "GADOPENTETATE", "GADOBUTROL", "GADOTERATE", "IOHEXOL", "IOPAMIDOL", "IODIXANOL",
    "LIDOCAINE", "BUPIVACAINE", "ROPIVACAINE", "PRILOCAINE", "PROPOFOL", "SEVOFLURANE",
    "ISOFLURANE", "DESFLURANE", "SUCCINYLCHOLINE", "ROCURONIUM", "VECURONIUM", "CISATRACURIUM",
    "FLUORESCEIN", "INDOCYANINE", "TECHNETIUM", "RADIUM",
}


def load_strict_non_oral_anda_generics() -> Tuple[Dict[str, str], Set[str]]:
    """
    Zwraca:
      - non_oral_routes: dict base_name -> główne drogi podania (np. 'INJECTION, INTRAVENOUS', 'OPHTHALMIC', 'INHALATION')
        wyłącznie dla substancji mających aktywne (RX/OTC) ANDA dla dróg innych niż ORAL (i niebędących jedynie solami doustnymi).
      - prelaunch_ds_blocked: substancje z aktywnym patentem Drug_Substance_Flag=='Y' na NDA przy <6 producentach generycznych.
    """
    today = datetime.date(2026, 11, 29)
    ds_patented_appls: Set[Tuple[str, str]] = set()
    with (OB_DIR / "patent.txt").open("r", encoding="utf-8", errors="ignore") as f:
        hdr = f.readline().strip().split("~")
        i_at, i_an = hdr.index("Appl_Type"), hdr.index("Appl_No")
        i_exp, i_ds, i_del = hdr.index("Patent_Expire_Date_Text"), hdr.index("Drug_Substance_Flag"), hdr.index("Delist_Flag")
        for line in f:
            p = line.rstrip("\r\n").split("~")
            if len(p) <= max(i_ds, i_exp):
                continue
            if p[i_ds].strip().upper() == "Y" and p[i_del].strip().upper() != "Y":
                try:
                    dt = datetime.datetime.strptime(p[i_exp].strip().replace("*PED", ""), "%b %d, %Y").date()
                    if dt > today:
                        ds_patented_appls.add((p[i_at].strip(), p[i_an].strip()))
                except Exception:
                    pass

    oral_bases: Set[str] = set()
    non_oral_route_map: Dict[str, Set[str]] = defaultdict(set)
    anda_applicants: Dict[str, Set[str]] = defaultdict(set)
    ndas: Dict[str, Set[Tuple[str, str]]] = defaultdict(set)
    unpatented_ndas: Dict[str, Set[Tuple[str, str]]] = defaultdict(set)

    with (OB_DIR / "products.txt").open("r", encoding="utf-8", errors="ignore") as f:
        hdr = f.readline().strip().split("~")
        i_ing, i_df = hdr.index("Ingredient"), hdr.index("DF;Route")
        i_at, i_an, i_type, i_app = hdr.index("Appl_Type"), hdr.index("Appl_No"), hdr.index("Type"), hdr.index("Applicant")
        for line in f:
            p = line.rstrip("\r\n").split("~")
            if len(p) <= max(i_ing, i_df, i_at, i_an, i_type, i_app):
                continue
            raw_ing = p[i_ing].strip().upper()
            if ";" in raw_ing:
                continue
            df_route = p[i_df].strip().upper()
            route = df_route.split(";")[-1].strip() if ";" in df_route else df_route
            base = _base_drug_name(raw_ing)
            if not base:
                continue
            base_root = base.split()[0]
            if base in EXCLUDED_DIAGNOSTIC_SURGICAL or base_root in EXCLUDED_DIAGNOSTIC_SURGICAL:
                continue
            at, an, mkt = p[i_at].strip().upper(), p[i_an].strip(), p[i_type].strip().upper()
            if at == "A" and mkt in ("RX", "OTC"):
                if "ORAL" in route:
                    oral_bases.add(base)
                else:
                    non_oral_route_map[base].add(route)
                    anda_applicants[base_root].add(p[i_app].strip())
            if at == "N" and "ORAL" not in route:
                ndas[base_root].add(("N", an))
                if ("N", an) not in ds_patented_appls:
                    unpatented_ndas[base_root].add(("N", an))

    prelaunch_blocked = {
        br for br, apps in anda_applicants.items()
        if ndas[br] and len(unpatented_ndas[br]) == 0 and len(apps) < 6
    }

    # Zostawiamy wyłącznie leki o podaniu NIE-doustnym (albo unikalne dla podania pozajelitowego/wziewnego/okulistycznego,
    # tzn. niebędące już w naszej liście 175 tabletek doustnych z Publikacji #2!)
    non_oral_only: Dict[str, str] = {}
    for base, routes in non_oral_route_map.items():
        if base in oral_bases:
            continue
        non_oral_only[base] = ", ".join(sorted(routes)[:2])

    return non_oral_only, prelaunch_blocked


def main():
    t0 = time.perf_counter()
    print("❤️ [KIERUNEK #2: NON-ORAL ANDA v8] Start: Pozajelitowe / Wziewne / Okulistyczne generyki ANDA", flush=True)

    non_oral_routes, prelaunch_ds_blocked = load_strict_non_oral_anda_generics()
    hi_genes, ts_genes, hi_pairs, ts_pairs = load_clingen_dosage_map()
    upstream_of, downstream_of, n_causal_edges, max_out_hub = load_omnipath_causal_network()

    bio = OctopusBioHippocampus.get_instance()
    assert bio.load_cached(), "Brak cache Hipokampu!"
    bio._ensure_safety_loaded()
    n_targets, n_diseases = len(bio.targets), len(bio.diseases)

    adme_profiles = load_rdkit_adme_profiles(bio.raw_dir)
    tsg_genes, onco_genes = load_target_tsg_and_oncogenes(bio.raw_dir)
    sig_faers_map = load_significant_faers_map(bio.raw_dir, min_count=10)
    target_syms = [(t.get("symbol") or "").upper() for t in bio.targets]
    sym_to_tidx = {sym: idx for idx, sym in enumerate(target_syms) if sym}

    dis_meta: Dict[int, Dict] = {}
    dmap = bio.disease_to_idx
    umbrella_ancestors: Set[int] = set()
    for pf in sorted((bio.raw_dir / "disease").glob("*.parquet")):
        tbl = pq.read_table(
            pf,
            columns=["id", "name", "description", "parents", "children", "exactSynonyms", "dbXRefs", "therapeuticAreas"],
        )
        for did, name, desc, pars, chs, syns, xrefs, tas in zip(
            tbl["id"].to_pylist(),
            tbl["name"].to_pylist(),
            tbl["description"].to_pylist(),
            tbl["parents"].to_pylist(),
            tbl["children"].to_pylist(),
            tbl["exactSynonyms"].to_pylist(),
            tbl["dbXRefs"].to_pylist(),
            tbl["therapeuticAreas"].to_pylist(),
        ):
            si = dmap.get(did)
            if si is None:
                continue
            pars_idx = [dmap[p] for p in (pars or []) if p in dmap and dmap[p] != si]
            chs_list = chs or []
            if len(chs_list) > 35 or (did in (tas or [])):
                umbrella_ancestors.add(si)
            xref_list = xrefs or []
            is_rare_orphan = did.startswith("Orphanet_") or any(
                str(x).startswith(("Orphanet:", "GARD:")) for x in xref_list
            )
            dis_meta[si] = {
                "id": did,
                "name": (name or "").strip(),
                "desc": (desc or "").strip(),
                "parents": pars_idx,
                "n_children": len(chs_list),
                "syns": syns or [],
                "is_rare_orphan": is_rare_orphan,
                "tas": set(tas or []),
            }

    safe_generic_indices = []
    seen_base_drugs = set()
    drug_targets_map: Dict[int, Set[str]] = {}
    drug_adme_map: Dict[int, Dict[str, float]] = {}
    drug_route_map: Dict[int, str] = {}

    for d_idx, d in enumerate(bio.drugs):
        row = bio.M_DT.getrow(d_idx)
        if row.nnz == 0:
            continue
        base = _base_drug_name(d.get("name") or "")
        if base not in non_oral_routes or base in seen_base_drugs:
            continue
        base_first = base.split()[0] if base else ""
        if base_first in prelaunch_ds_blocked:
            seen_base_drugs.add(base)
            continue
        cid = d.get("id", "")
        if bio._safety_warnings.get(cid):
            continue
        t_syms = {target_syms[int(t)] for t in row.indices if target_syms[int(t)]}
        if len(t_syms) > MAX_ALLOWED_TARGETS:
            seen_base_drugs.add(base)
            continue
        sig_f = sig_faers_map.get(cid, [])
        if any(any(k in ev for k in CARDIO_FAERS_FLAGS) for ev in sig_f):
            seen_base_drugs.add(base)
            continue
        # UWAGA KIERUNEK #2: Nie wymagamy gi_ok (wchłaniania jelitowego), bo to leki IV / wziewne / okulistyczne / miejscowe!
        adme = adme_profiles.get(cid) or {"mw": 0.0, "tpsa": 0.0, "logp": 0.0, "gi_ok": False, "bbb_ok": False}

        seen_base_drugs.add(base)
        safe_generic_indices.append(d_idx)
        drug_targets_map[d_idx] = t_syms
        drug_adme_map[d_idx] = adme
        drug_route_map[d_idx] = non_oral_routes[base]

    print(f"💉 [Kierunek #2] Aktywne NIE-doustne generyki ANDA (IV/Inh/Ophth/Topical): {len(safe_generic_indices)}", flush=True)

    # Czysta biologia genetyczna
    dt_dir = bio.raw_dir / "associations_by_datatype"
    tmap = bio.target_to_idx
    td_r_chunks, td_c_chunks, td_v_chunks = [], [], []
    gen_scores_map: Dict[Tuple[int, int], float] = {}

    for pf in sorted(dt_dir.glob("*.parquet")):
        pfile = pq.ParquetFile(pf)
        for rg in range(pfile.num_row_groups):
            tbl = pfile.read_row_group(rg, columns=["targetId", "diseaseId", "aggregationValue", "associationScore"])
            rr, cc, vv = [], [], []
            for tid, did, dt, s in zip(
                tbl["targetId"].to_pylist(),
                tbl["diseaseId"].to_pylist(),
                tbl["aggregationValue"].to_pylist(),
                tbl["associationScore"].to_pylist(),
            ):
                w = DATATYPE_WEIGHTS.get(dt)
                if w is None or s is None or s < 0.05:
                    continue
                it, id_ = tmap.get(tid), dmap.get(did)
                if it is not None and id_ is not None:
                    rr.append(it)
                    cc.append(id_)
                    vv.append(float(s) * w)
                    if dt == "genetic_association" and s >= 0.65:
                        key = (it, id_)
                        if s > gen_scores_map.get(key, 0.0):
                            gen_scores_map[key] = float(s)
            if rr:
                td_r_chunks.append(np.array(rr, dtype=np.int32))
                td_c_chunks.append(np.array(cc, dtype=np.int32))
                td_v_chunks.append(np.array(vv, dtype=np.float32))

    M_TD_direct = sp.csc_matrix(
        (np.concatenate(td_v_chunks), (np.concatenate(td_r_chunks), np.concatenate(td_c_chunks))),
        shape=(n_targets, n_diseases),
        dtype=np.float32,
    )

    diseases_with_approval: Set[int] = set()
    approved_drug_disease_bases: Set[Tuple[str, int]] = set()
    trialed_drug_disease_bases: Set[Tuple[str, int]] = set()
    approved_drug_disease_names: Dict[str, List[str]] = defaultdict(list)

    for pf in sorted((bio.raw_dir / "known_drugs").glob("*.parquet")):
        tbl = pq.read_table(pf, columns=["drugId", "diseaseId", "maxClinicalStage"])
        for dr_id, dis_id, st in zip(
            tbl["drugId"].to_pylist(), tbl["diseaseId"].to_pylist(), tbl["maxClinicalStage"].to_pylist()
        ):
            si = dmap.get(dis_id)
            di = bio.drug_to_idx.get(dr_id)
            if si is None:
                continue
            st_up = str(st).upper()
            if st_up == "APPROVAL":
                diseases_with_approval.add(si)
            if di is not None:
                dbase = _base_drug_name(bio.drugs[di].get("name") or "")
                if dbase:
                    trialed_drug_disease_bases.add((dbase, si))
                    if st_up == "APPROVAL":
                        approved_drug_disease_bases.add((dbase, si))
                        aname = dis_meta.get(si, {}).get("name", "").lower()
                        if aname and len(aname) >= 5:
                            approved_drug_disease_names[dbase].append(aname)

    def specific_parents_1_2(si: int) -> List[int]:
        p1 = [p for p in dis_meta.get(si, {}).get("parents", []) if p not in umbrella_ancestors]
        p2 = []
        for p in p1:
            for gp in dis_meta.get(p, {}).get("parents", []):
                if gp not in umbrella_ancestors and gp not in p1 and gp != si:
                    p2.append(gp)
        return p1 + p2

    orphan_disease_indices = []
    for si, meta in dis_meta.items():
        did = meta["id"]
        if not did.startswith(ALLOWED_DISEASE_PREFIXES):
            continue
        if not meta["is_rare_orphan"]:
            continue
        if meta["n_children"] > MAX_TARGET_DISEASE_CHILDREN:
            continue
        if si in diseases_with_approval or M_TD_direct[:, si].nnz == 0:
            continue
        dname = meta["name"]
        if not dname or len(dname) < 4 or any(k in dname.lower() for k in NON_DISEASE_KEYWORDS):
            continue
        if any(uk in dname.lower() for uk in UMBRELLA_NAME_KEYWORDS):
            continue
        orphan_disease_indices.append(si)

    sym_to_safe_drugs: Dict[str, List[Tuple[int, str, str]]] = defaultdict(list)
    for d_idx in safe_generic_indices:
        row = bio.M_DT.getrow(d_idx)
        for t_idx in row.indices:
            sym = target_syms[int(t_idx)]
            if sym:
                moa = bio.moa_lookup.get((d_idx, int(t_idx)), "Modulator")
                pol = _classify_polarity(moa)
                sym_to_safe_drugs[sym].append((d_idx, moa, pol))

    def classify_pair_polarity(sym_target: str, dis_id: str, dis_name: str, dis_desc: str, is_neoplasm: bool) -> str:
        if (sym_target, dis_id) in GERMLINE_GOF_GENES_OVERRIDES:
            return GERMLINE_GOF_GENES_OVERRIDES[(sym_target, dis_id)]
        if sym_target in GERMLINE_LOF_SUPPRESSORS:
            return "LOF"
        if is_neoplasm:
            if sym_target in tsg_genes:
                return "LOF"
            if sym_target in onco_genes:
                return "GOF"
        blob = f"{dis_name} {dis_desc}".lower().replace("attention deficit hyperactivity", "adhd").replace("attention-deficit/hyperactivity", "adhd")
        has_gof_text = any(k in blob for k in EXPLICIT_GOF_TEXT_SIGNALS)
        has_lof_text = any(k in blob for k in EXPLICIT_LOF_TEXT_SIGNALS) or ("microdeletion" in blob)
        if has_lof_text and not has_gof_text:
            return "LOF"
        if has_gof_text and not has_lof_text:
            return "GOF"
        if has_lof_text and has_gof_text:
            return "UNKNOWN"
        if (sym_target, dis_id) in hi_pairs:
            return "LOF"
        if (sym_target, dis_id) in ts_pairs:
            return "GOF"
        if not is_neoplasm and sym_target in hi_genes:
            return "LOF"
        if not is_neoplasm and sym_target in ts_genes:
            return "GOF"
        return "UNKNOWN"

    candidates = []
    for si in orphan_disease_indices:
        meta = dis_meta[si]
        dis_id = meta["id"]
        dis_name = meta["name"]
        dis_desc = meta["desc"]
        dis_low = dis_name.lower()
        blob_low = f"{dis_name} {dis_desc}".lower()

        is_neoplasm = any(k in dis_low for k in NEOPLASM_KEYWORDS)
        is_congenital_structural = (not is_neoplasm) and any(k in blob_low for k in CONGENITAL_STRUCTURAL_KEYWORDS)
        is_receptor_resistance = any(k in blob_low for k in RECEPTOR_RESISTANCE_KEYWORDS)
        is_cns = ((not is_neoplasm) and bool(meta["tas"] & {"MONDO_0005071", "EFO_0000618", "MONDO_0002025"})) or any(
            k in blob_low for k in CNS_DISEASE_KEYWORDS_V7
        )
        is_epilepsy = any(k in dis_low for k in ("epilep", "seizure", "convuls", "encephalopathy"))
        is_cardiac = any(k in dis_low for k in ("cardiac", "arrhythmia", "atrial", "ventricular", "heart", "myocard", "qt"))

        pars_1_2 = specific_parents_1_2(si)
        col_direct = M_TD_direct[:, si]
        strong_b_genes = [
            (int(t_b), gen_scores_map[(int(t_b), si)])
            for t_b in col_direct.indices
            if gen_scores_map.get((int(t_b), si), 0.0) >= 0.60
        ]
        if not strong_b_genes:
            continue

        def common_safety_checks(d_idx: int, is_inh: bool, is_act: bool, sym_a: str, sym_b: str) -> bool:
            dbase = _base_drug_name(bio.drugs[d_idx].get("name") or "")
            cid = bio.drugs[d_idx].get("id", "")
            route_str = drug_route_map[d_idx]
            routes = {r.strip().upper() for r in route_str.split(",")}

            # 1. Wykluczenie środków czysto diagnostycznych (np. Cosyntropin / Synacthen w teście FGD1 MC2R)
            if dbase in {"COSYNTROPIN"}:
                return False

            # 2. Cytotoxic / DNMT1 Malignancy Gate (Decitabine/Azacitidine wyłącznie w nowotworach!)
            if sym_a == "DNMT1" and not is_neoplasm:
                return False

            # 3. AIMAH (MONDO_0020735): ektopowe receptory ADRB2/PTH1R/GNRHR powodują hiperkortyzolemię po agonistach!
            if (dis_id == "MONDO_0020735" or "macronodular adrenal hyperplasia" in dis_low) and is_act:
                return False

            # 4. Systemic vs Local Delivery Gate
            systemic_routes = {"INTRAVENOUS", "INJECTION", "SUBCUTANEOUS", "INTRAMUSCULAR"}
            is_ocular = any(o in blob_low for o in ("eye", "retina", "retinal", "macular", "cornea", "glaucoma", "optic", "uve", "vision", "blind", "cataract", "vitreo"))
            is_skin = any(s in blob_low for s in ("skin", "cutan", "dermal", "epiderm", "ichthyos", "kerato", "alopecia", "hair", "nail", "psoria"))
            is_resp = any(w in blob_low for w in ("pulmonary", "lung", "bronch", "asthma", "airway", "ciliary dyskinesia"))
            if not (routes & systemic_routes):
                if ("OPHTHALMIC" in routes and is_ocular) or ("TOPICAL" in routes and is_skin) or (("INHALATION" in routes or "NASAL" in routes) and is_resp):
                    pass
                else:
                    return False

            if is_congenital_structural or any(w in dis_low for w in ("agenesis", "atresia", "aplasia")):
                return False
            if (sym_b, dis_id) in PARADOXICAL_GENE_DISEASE_PAIRS or (sym_a, dis_id) in PARADOXICAL_GENE_DISEASE_PAIRS:
                return False
            if is_receptor_resistance and is_act and sym_a == sym_b:
                return False
            for p_si in pars_1_2:
                if (dbase, p_si) in approved_drug_disease_bases or (dbase, p_si) in trialed_drug_disease_bases:
                    return False
            for app_n in approved_drug_disease_names.get(dbase, ()):
                if app_n in dis_low or dis_low in app_n:
                    return False

            all_t = drug_targets_map[d_idx]
            sig_f = sig_faers_map.get(cid, [])
            if is_inh and not is_cardiac and (all_t & CARDIO_OFF_TARGETS):
                return False
            if is_epilepsy:
                if is_inh and "SCN1A" in all_t and sym_b != "SCN1A":
                    return False
                if any(any(k in ev for k in SEIZURE_FAERS_FLAGS) for ev in sig_f):
                    return False
            sig_f_norm = [
                ev.replace("aemia", "emia").replace("oedema", "edema").replace("haem", "hem").replace("oesoph", "esoph")
                for ev in sig_f
            ]
            if faers_causes_disease(sig_f_norm, dis_name, meta["syns"]):
                return False
            if any(k in dis_low for k in ("agammaglobulinemia", "immunodeficiency")) and any(
                any(x in ev for x in ("neutropenia", "leukopenia", "infection", "immunosuppression", "lymphopenia"))
                for ev in sig_f_norm
            ):
                return False
            if is_cardiac and (
                (all_t & ONCOLOGY_QT_TKIS)
                or any(any(q in ev for q in ("qt prolonged", "electrocardiogram qt", "torsade", "arrhythmia")) for ev in sig_f)
            ):
                return False
            if (sym_b == "BTK" or "agammaglobulinemia" in dis_low) and ("ABL1" in all_t or "BTK" in all_t):
                return False
            if any(w in dis_low for w in ("glycogen storage", "diabetes", "immunodeficiency", "agammaglobulinemia")) and sym_a == "NR3C1":
                return False
            if dis_id == "MONDO_0021020" or "crigler-najjar syndrome type 1" in dis_low:
                return False
            adme = drug_adme_map[d_idx]
            if is_cns and not adme["bbb_ok"]:
                return False
            return True

        for t_b, g_sc in strong_b_genes:
            sym_b = target_syms[t_b]
            pair_mech = classify_pair_polarity(sym_b, dis_id, dis_name, dis_desc, is_neoplasm)
            if pair_mech == "UNKNOWN":
                continue

            for d_idx, moa, pol in sym_to_safe_drugs.get(sym_b, ()):
                is_inh, is_act = "BLOKUJE" in pol, "POBUDZA" in pol
                if not (is_inh or is_act):
                    continue
                if is_inh and (pair_mech != "GOF" or sym_b in tsg_genes):
                    continue
                if is_act and (pair_mech != "LOF" or sym_b in onco_genes):
                    continue
                if not common_safety_checks(d_idx, is_inh, is_act, sym_b, sym_b):
                    continue
                d_name = bio.drugs[d_idx].get("name", "")
                n_t = len(drug_targets_map[d_idx])
                adme = drug_adme_map[d_idx]
                candidates.append({
                    "confidence_tier": "Tier 1",
                    "hop": "2-Hop",
                    "score": round(g_sc * (1.0 + 0.15 / max(1, n_t)), 4),
                    "drug_name": d_name, "drug_base": _base_drug_name(d_name),
                    "route": drug_route_map[d_idx],
                    "chembl_id": bio.drugs[d_idx].get("id", ""),
                    "n_drug_targets": n_t,
                    "mw": adme["mw"], "tpsa": adme["tpsa"], "logp": adme["logp"],
                    "bbb": "BBB:YES" if adme["bbb_ok"] else "BBB:NO",
                    "is_cns": "CNS:YES" if is_cns else "CNS:NO",
                    "disease_name": dis_name, "disease_id": dis_id,
                    "parent_names": [dis_meta[p]["name"] for p in pars_1_2[:2]],
                    "syns": meta["syns"][:3],
                    "target_a": sym_b, "target_b": sym_b,
                    "causal_chain": f"Drug --({'Inh' if is_inh else 'Act'})--> {sym_b} ({pair_mech})",
                    "curation_effort": 99,
                    "polarity_badge": "Inh -> GoF (Direct)" if is_inh else "Act -> LoF (Direct)",
                    "human_genetics_score": round(g_sc, 4),
                })

            if pair_mech == "GOF":
                for sym_a, sign, rtype, eff, src_short in downstream_of.get(sym_b, ()):
                    if sign != 1 or sym_a in tsg_genes:
                        continue
                    t_a = sym_to_tidx.get(sym_a)
                    if t_a is not None and (t_a, si) in gen_scores_map:
                        continue
                    for d_idx, moa, pol in sym_to_safe_drugs.get(sym_a, ()):
                        if "BLOKUJE" not in pol or not common_safety_checks(d_idx, True, False, sym_a, sym_b):
                            continue
                        d_name = bio.drugs[d_idx].get("name", "")
                        n_t = len(drug_targets_map[d_idx])
                        adme = drug_adme_map[d_idx]
                        eff_w = min(1.0, 0.75 + 0.03 * min(eff, 8))
                        candidates.append({
                            "confidence_tier": "Tier 1" if (rtype == "transcriptional" and eff >= 5) else "Tier 2",
                            "hop": "3-Hop",
                            "score": round(g_sc * eff_w * (1.0 + 0.15 / max(1, n_t)), 4),
                            "drug_name": d_name, "drug_base": _base_drug_name(d_name),
                            "route": drug_route_map[d_idx],
                            "chembl_id": bio.drugs[d_idx].get("id", ""),
                            "n_drug_targets": n_t,
                            "mw": adme["mw"], "tpsa": adme["tpsa"], "logp": adme["logp"],
                            "bbb": "BBB:YES" if adme["bbb_ok"] else "BBB:NO",
                            "is_cns": "CNS:YES" if is_cns else "CNS:NO",
                            "disease_name": dis_name, "disease_id": dis_id,
                            "parent_names": [dis_meta[p]["name"] for p in pars_1_2[:2]],
                            "syns": meta["syns"][:3],
                            "target_a": sym_a, "target_b": sym_b,
                            "causal_chain": f"{sym_b}(GoF) --[+1]--> {sym_a} <--[Inh]-- Drug ({src_short}, n={eff})",
                            "curation_effort": eff,
                            "polarity_badge": "Downstream Block (GoF -> +1 -> Inh)",
                            "human_genetics_score": round(g_sc, 4),
                        })
            elif pair_mech == "LOF" and not is_receptor_resistance:
                for sym_a, sign, rtype, eff, src_short in upstream_of.get(sym_b, ()):
                    t_a = sym_to_tidx.get(sym_a)
                    if t_a is not None and (t_a, si) in gen_scores_map:
                        continue
                    for d_idx, moa, pol in sym_to_safe_drugs.get(sym_a, ()):
                        is_inh, is_act = "BLOKUJE" in pol, "POBUDZA" in pol
                        if sign == 1 and is_act and sym_a not in onco_genes and common_safety_checks(d_idx, False, True, sym_a, sym_b):
                            chain_str = f"Drug --[Act]--> {sym_a} --[+1 {rtype[:5]}]--> {sym_b}(LoF) ({src_short}, n={eff})"
                            badge = "Upregulation (Act * +1 = +1)"
                        elif sign == -1 and is_inh and sym_a not in tsg_genes and common_safety_checks(d_idx, True, False, sym_a, sym_b):
                            chain_str = f"Drug --[Inh]--> {sym_a} --[-1 {rtype[:5]}]--> {sym_b}(LoF) ({src_short}, n={eff})"
                            badge = "Disinhibition (Inh * -1 = +1)"
                        else:
                            continue
                        d_name = bio.drugs[d_idx].get("name", "")
                        n_t = len(drug_targets_map[d_idx])
                        adme = drug_adme_map[d_idx]
                        eff_w = min(1.0, 0.75 + 0.03 * min(eff, 8))
                        candidates.append({
                            "confidence_tier": "Tier 1" if (rtype == "transcriptional" and eff >= 5) else "Tier 2",
                            "hop": "3-Hop",
                            "score": round(g_sc * eff_w * (1.0 + 0.15 / max(1, n_t)), 4),
                            "drug_name": d_name, "drug_base": _base_drug_name(d_name),
                            "route": drug_route_map[d_idx],
                            "chembl_id": bio.drugs[d_idx].get("id", ""),
                            "n_drug_targets": n_t,
                            "mw": adme["mw"], "tpsa": adme["tpsa"], "logp": adme["logp"],
                            "bbb": "BBB:YES" if adme["bbb_ok"] else "BBB:NO",
                            "is_cns": "CNS:YES" if is_cns else "CNS:NO",
                            "disease_name": dis_name, "disease_id": dis_id,
                            "parent_names": [dis_meta[p]["name"] for p in pars_1_2[:2]],
                            "syns": meta["syns"][:3],
                            "target_a": sym_a, "target_b": sym_b,
                            "causal_chain": chain_str,
                            "curation_effort": eff,
                            "polarity_badge": badge,
                            "human_genetics_score": round(g_sc, 4),
                        })

    best_by_pair = {}
    for c in candidates:
        k = (c["drug_base"], c["disease_id"])
        prev = best_by_pair.get(k)
        if prev is None or (c["confidence_tier"] == "Tier 1" and prev["confidence_tier"] != "Tier 1") or (
            c["confidence_tier"] == prev["confidence_tier"] and c["score"] > prev["score"]
        ):
            best_by_pair[k] = c

    ranked = sorted(
        best_by_pair.values(),
        key=lambda x: (0 if x["confidence_tier"] == "Tier 1" else 1, -x["score"], -x["human_genetics_score"]),
    )

    def diversify(pool, cap):
        out = []
        d_cnt, s_cnt, b_cnt = Counter(), Counter(), Counter()
        for c in pool:
            if d_cnt[c["drug_base"]] >= 2 or s_cnt[c["disease_id"]] >= 2 or b_cnt[(c["target_a"], c["target_b"])] >= 2:
                continue
            out.append(c)
            d_cnt[c["drug_base"]] += 1
            s_cnt[c["disease_id"]] += 1
            b_cnt[(c["target_a"], c["target_b"])] += 1
            if len(out) >= cap:
                break
        return out

    tier1_pool = [c for c in ranked if c["confidence_tier"] == "Tier 1"]
    top_for_nih = diversify(tier1_pool, 18)
    print(f"🛡️ Znaleziono {len(ranked)} par ({len(tier1_pool)} Tier 1). Weryfikuję TOP {len(top_for_nih)} w NIH...", flush=True)

    for c in top_for_nih:
        q_terms = clean_disease_query_terms(c["disease_name"], c["parent_names"], c["syns"])
        ct, pm, q_used = check_nih_normalized(c["drug_base"], q_terms)
        c["clinical_trials_norm"] = ct
        c["pubmed_norm"] = pm
        time.sleep(0.35)

    with OUT_CSV.open("w", newline="", encoding="utf-8") as f:
        fieldnames = [
            "confidence_tier", "hop", "score", "polarity_badge", "drug_name", "route", "chembl_id", "n_drug_targets",
            "mw", "tpsa", "logp", "bbb", "is_cns", "disease_name", "disease_id",
            "target_a", "target_b", "causal_chain", "curation_effort", "human_genetics_score",
        ]
        w = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        w.writeheader()
        for row in ranked:
            w.writerow(row)

    elapsed = round(time.perf_counter() - t0, 2)
    OUT_JSON.write_text(
        json.dumps(
            {
                "elapsed_s": elapsed,
                "non_oral_anda_generics": len(safe_generic_indices),
                "total_pairs": len(ranked),
                "tier1_count": len(tier1_pool),
                "top_nih_verified": top_for_nih,
            },
            indent=2,
            ensure_ascii=False,
        ) + "\n",
        encoding="utf-8",
    )
    print(f"✅ NON_ORAL_DONE | generics={len(safe_generic_indices)} | total_pairs={len(ranked)} | tier1={len(tier1_pool)} | elapsed={elapsed}s", flush=True)


if __name__ == "__main__":
    main()
