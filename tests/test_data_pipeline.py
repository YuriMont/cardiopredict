"""
Suíte de Testes Automatizados para o Pipeline de Dados e Harmonização Multilabel.
"""

from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

# Garante resolução do diretório raiz `src` mesmo quando executado diretamente
SRC_DIR = Path(__file__).resolve().parent.parent / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

import duckdb
import h5py
import numpy as np
import pandas as pd
import torch

from core.constants import (
    CLASS_METADATA,
    DEFAULT_DB_PATH,
    FORM_CLASSES,
    NUM_CLASSES,
    PROCESSED_DATA_DIR,
    SUBCLASSES,
    SUPERCLASSES,
    TARGET_CLASSES,
)
from data.database import create_schema
from data.dataset import CardioECGDataset
from data.labels import build_processed_labels
from models.evaluation import compute_detailed_multilabel_metrics
from models.tuning import compute_masked_weighted_loss, compute_multilabel_macro_auc
from processing.measurements import clean_machine_measurements
from processing.ontology import (
    HIERARCHY_PARENTS,
    MASKED_CLASSES_BY_SOURCE,
    MIMIC_LEXICAL_RULES,
    NORM_EXCLUSION_CLASSES,
    PTBXL_SCP_TO_TARGETS,
    map_exam_statements,
)
from processing.signal import (
    interpolate_missing_and_validate,
    resample_ecg_signal,
)


class TestDataPipeline(unittest.TestCase):
    """Testes automatizados de ontologia, DuckDB e persistência HDF5."""

    def test_taxonomy_constants(self) -> None:
        """Valida a integridade da Ontologia v4 (5 superclasses + 27 subclasses = 32)."""
        self.assertEqual(len(SUPERCLASSES), 5)
        self.assertEqual(len(SUBCLASSES), 27)
        self.assertEqual(len(TARGET_CLASSES), 32)
        self.assertEqual(NUM_CLASSES, 32)
        self.assertEqual(len(set(TARGET_CLASSES)), 32)
        self.assertIn("NORM", SUPERCLASSES)
        self.assertIn("MI", SUPERCLASSES)
        self.assertIn("AFIB", SUBCLASSES)
        self.assertIn("AMI", SUBCLASSES)
        self.assertIn("HAVB", SUBCLASSES)
        self.assertIn("LAE", SUBCLASSES)
        self.assertIn("LVOLT", SUBCLASSES)
        self.assertNotIn("STEMI", TARGET_CLASSES)
        self.assertNotIn("STE", TARGET_CLASSES)
        self.assertNotIn("2AVB", TARGET_CLASSES)
        self.assertNotIn("3AVB", TARGET_CLASSES)
        # Preserva compatibilidade de índices 0..14 (IMI no índice 13)
        self.assertEqual(TARGET_CLASSES[13], "IMI")
        self.assertEqual(FORM_CLASSES, frozenset({"STD", "LVOLT"}))
        # 100% cobertura bi-hospitalar: zero classes mascaradas por fonte
        self.assertEqual(MASKED_CLASSES_BY_SOURCE, {})

        valid_targets = set(TARGET_CLASSES)
        # Metadados SNOMED-CT / SCP-ECG completos para todas as 32 classes
        self.assertEqual(set(CLASS_METADATA.keys()), valid_targets)
        for cls_name, meta in CLASS_METADATA.items():
            self.assertEqual(meta.code, cls_name)
            self.assertTrue(meta.snomed_ct.isdigit(), f"SNOMED inválido: {meta}")
            self.assertTrue(len(meta.scp_codes) >= 1)
            if meta.parent is not None:
                self.assertIn(meta.parent, valid_targets)

        for code, targets in PTBXL_SCP_TO_TARGETS.items():
            self.assertTrue(
                set(targets).issubset(valid_targets), f"PTB-XL {code} -> {targets}"
            )
        for rule in MIMIC_LEXICAL_RULES:
            self.assertTrue(set(rule.targets).issubset(valid_targets))
        for parent, children in HIERARCHY_PARENTS.items():
            self.assertIn(parent, valid_targets)
            self.assertTrue(set(children).issubset(valid_targets))
        self.assertTrue(NORM_EXCLUSION_CLASSES.issubset(valid_targets))
        for masked in MASKED_CLASSES_BY_SOURCE.values():
            self.assertTrue(masked.issubset(valid_targets))

    def test_ontology_ptbxl_mapping_and_masking(self) -> None:
        """Valida mapeamento SCP-ECG, likelihoods e simetria bi-hospitalar no PTB-XL."""
        labels, weights = map_exam_statements(
            ["IMI", "SR"], is_ptbxl=True, likelihoods=[100.0, 0.0]
        )
        self.assertEqual(labels["IMI"], 1)
        self.assertEqual(labels["MI"], 1)
        self.assertEqual(labels["SR"], 1)
        self.assertEqual(labels["NORM"], 0)
        self.assertEqual(weights["IMI"], 1.0)
        self.assertEqual(weights["MI"], 1.0)
        self.assertEqual(weights["SR"], 1.0)  # likelihood=0.0 em ritmo -> certeza (1.0)
        # Nenhuma classe permanentemente mascarada no PTB-XL na v4
        self.assertTrue(all(w > 0.0 for w in weights.values()))

        # Incerteza via likelihood (0 < likelihood < 80 -> 0.5)
        _, weights_unc = map_exam_statements(
            ["AMI", "LVH"], is_ptbxl=True, likelihoods=[50.0, 80.0]
        )
        self.assertEqual(weights_unc["AMI"], 0.5)
        self.assertEqual(weights_unc["MI"], 0.5)
        self.assertEqual(weights_unc["LVH"], 1.0)
        self.assertEqual(weights_unc["HYP"], 1.0)

        # INJ* ativa território + MI; INJLA vai para LMI
        labels_inj, _ = map_exam_statements(["INJAS", "INJLA"], is_ptbxl=True)
        self.assertEqual(labels_inj["AMI"], 1)
        self.assertEqual(labels_inj["LMI"], 1)
        self.assertEqual(labels_inj["MI"], 1)

        # 2AVB/3AVB -> HAVB+CD; LAO/LAE -> LAE+HYP
        labels_v4, _ = map_exam_statements(["2AVB", "LAO/LAE"], is_ptbxl=True)
        self.assertEqual(labels_v4["HAVB"], 1)
        self.assertEqual(labels_v4["CD"], 1)
        self.assertEqual(labels_v4["LAE"], 1)
        self.assertEqual(labels_v4["HYP"], 1)

        labels_3avb, _ = map_exam_statements(["3AVB"], is_ptbxl=True)
        self.assertEqual(labels_3avb["HAVB"], 1)
        self.assertEqual(labels_3avb["CD"], 1)

        # ILBBB, LPFB, WPW sobem apenas para CD; NDT/ISCLA -> STTC; LNGQT -> LNGQT+STTC
        labels_cd, _ = map_exam_statements(
            ["ILBBB", "LPFB", "WPW", "NDT", "ISCLA", "LNGQT"], is_ptbxl=True
        )
        self.assertEqual(labels_cd["CD"], 1)
        self.assertEqual(labels_cd["CLBBB"], 0)
        self.assertEqual(labels_cd["LAFB"], 0)
        self.assertEqual(labels_cd["STTC"], 1)
        self.assertEqual(labels_cd["STTC_ISCA"], 0)
        self.assertEqual(labels_cd["LNGQT"], 1)

        # Códigos `form` puros NÃO contaminam as superclasses diagnósticas nem zeram NORM
        labels_form, _ = map_exam_statements(
            [
                "NORM",
                "STD_",
                "LVOLT",
                "STE_",
                "INVT",
                "LOWT",
                "NT_",
                "TAB_",
                "VCLVH",
                "LPR",
            ],
            is_ptbxl=True,
        )
        self.assertEqual(labels_form["NORM"], 1)
        self.assertEqual(labels_form["STTC"], 0)
        self.assertEqual(labels_form["HYP"], 0)
        self.assertEqual(labels_form["CD"], 0)
        self.assertEqual(labels_form["LVH"], 0)
        self.assertEqual(labels_form["1AVB"], 0)
        self.assertEqual(labels_form["STD"], 1)
        self.assertEqual(labels_form["LVOLT"], 1)

        # SBRAD/STACH/SARRH propagam para SR no PTB-XL (simetria com MIMIC)
        labels_sbrad, _ = map_exam_statements(["SBRAD"], is_ptbxl=True)
        self.assertEqual(labels_sbrad["SBRAD"], 1)
        self.assertEqual(labels_sbrad["SR"], 1)
        labels_sarrh, _ = map_exam_statements(["SARRH"], is_ptbxl=True)
        self.assertEqual(labels_sarrh["SR"], 1)

        # SVTAC/PSVT mapeiam para SVT e excluem NORM
        labels_svt, _ = map_exam_statements(["NORM", "SVTAC"], is_ptbxl=True)
        self.assertEqual(labels_svt["SVT"], 1)
        self.assertEqual(labels_svt["NORM"], 0)

        # NORM excluído por AFIB/AFLT/PACE, permitido com SBRAD
        labels_norm_afib, _ = map_exam_statements(["NORM", "AFIB"], is_ptbxl=True)
        self.assertEqual(labels_norm_afib["NORM"], 0)
        labels_norm_pace, _ = map_exam_statements(["NORM", "PACE"], is_ptbxl=True)
        self.assertEqual(labels_norm_pace["NORM"], 0)
        labels_norm_sbrad, _ = map_exam_statements(["NORM", "SBRAD"], is_ptbxl=True)
        self.assertEqual(labels_norm_sbrad["NORM"], 1)

    def test_ontology_mimic_lexical_mapping_and_uncertainty(self) -> None:
        """Valida extração léxica, exclusões explícitas e pesos monotônicos no MIMIC."""
        statements = [
            "sinus rhythm",
            "possible anterior infarct - age undetermined",
            "left ventricular hypertrophy",
        ]
        labels, weights = map_exam_statements(statements, is_ptbxl=False)

        self.assertEqual(labels["SR"], 1)
        self.assertEqual(labels["AMI"], 1)
        self.assertEqual(labels["MI"], 1)
        self.assertEqual(labels["LVH"], 1)
        self.assertEqual(labels["HYP"], 1)
        self.assertEqual(labels["NORM"], 0)
        self.assertEqual(weights["AMI"], 0.5)
        self.assertEqual(weights["MI"], 0.5)
        self.assertEqual(weights["LVH"], 1.0)

        # Pai categórico (1.0) NÃO deve ser rebaixado por filho incerto (0.5)
        _, weights_mono = map_exam_statements(
            ["old infarct", "possible anterior infarct"], is_ptbxl=False
        )
        self.assertEqual(weights_mono["MI"], 1.0)
        self.assertEqual(weights_mono["AMI"], 0.5)

    def test_ontology_mimic_regression_fixes(self) -> None:
        """Valida regressões léxicas da Ontologia v4 (HAVB, LAE, LVOLT, STD/STTC, MI/INJ)."""
        # incomplete rbbb não pode ativar CRBBB
        labels_rbbb, _ = map_exam_statements(["incomplete rbbb"], is_ptbxl=False)
        self.assertEqual(labels_rbbb["IRBBB"], 1)
        self.assertEqual(labels_rbbb["CRBBB"], 0)

        # ST depression + acute infarct ativa STD e MI (sem falsos positivos territoriais)
        labels_std, _ = map_exam_statements(
            ["marked precordial st depression, consider acute infarct"], is_ptbxl=False
        )
        self.assertEqual(labels_std["STD"], 1)
        self.assertEqual(labels_std["MI"], 1)

        # early repolarization e pericardite NÃO ativam MI nem STTC
        labels_er, _ = map_exam_statements(
            [
                "inferior st elevation - possible early repolarization",
                "extensive st elevation - consider pericarditis",
            ],
            is_ptbxl=False,
        )
        self.assertEqual(labels_er["MI"], 0)
        self.assertEqual(labels_er["IMI"], 0)
        self.assertEqual(labels_er["STTC"], 0)

        # st junctional depression agora vai para STD (form), sem contaminar STTC (simetria STD_)
        labels_jd, _ = map_exam_statements(
            ["st junctional depression is nonspecific"], is_ptbxl=False
        )
        self.assertEqual(labels_jd["STD"], 1)
        self.assertEqual(labels_jd["STTC"], 0)

        # Alterações inespecíficas de onda T (incl. variantes sem 'wave') -> STTC; prolonged qt -> LNGQT+STTC
        labels_tw, _ = map_exam_statements(
            [
                "inferior t wave changes are nonspecific",
                "nonspecific t abnormalities, lateral leads",
                "inferior/lateral t changes are nonspecific",
                "prolonged qt interval",
            ],
            is_ptbxl=False,
        )
        self.assertEqual(labels_tw["STTC"], 1)
        self.assertEqual(labels_tw["LNGQT"], 1)
        self.assertEqual(labels_tw["STTC_ISCI"], 0)

        # SA block (Mobitz II em qualquer ordem) NÃO pode ativar HAVB nem CD
        for sa_stmt in (
            "sinus rhythm with 2nd degree (mobitz ii) sa block",
            "- sino-atrial 2nd degree mobitz ii block",
        ):
            labels_sa, _ = map_exam_statements([sa_stmt], is_ptbxl=False)
            self.assertEqual(labels_sa["HAVB"], 0, sa_stmt)
            self.assertEqual(labels_sa["CD"], 0, sa_stmt)

        # Infarto agudo com supra-ST / lesão ativa MI e parede correspondente (espelhando INJ*)
        labels_inf_ste, weights_inf_ste = map_exam_statements(
            ["inferior st elevation, consider acute infarct"], is_ptbxl=False
        )
        self.assertEqual(labels_inf_ste["IMI"], 1)
        self.assertEqual(labels_inf_ste["MI"], 1)
        self.assertEqual(weights_inf_ste["IMI"], 0.5)

        labels_inj, _ = map_exam_statements(
            [
                "st elevation, consider anterior injury",
                "lateral st elevation - cannot rule out myocardial injury",
            ],
            is_ptbxl=False,
        )
        self.assertEqual(labels_inj["AMI"], 1)
        self.assertEqual(labels_inj["LMI"], 1)
        self.assertEqual(labels_inj["MI"], 1)

        labels_stemi_alert, weights_stemi_alert = map_exam_statements(
            ["*** consider acute st elevation mi ***"], is_ptbxl=False
        )
        self.assertEqual(labels_stemi_alert["MI"], 1)
        self.assertEqual(weights_stemi_alert["MI"], 0.5)

        # Correções v4: av block complete (third degree), intraventricular conduction defect,
        # LAE, LVOLT, afib/flutter e a-flutter/fibrillation
        labels_v4_fixes, weights_v4_fixes = map_exam_statements(
            [
                "av block, complete (third degree)",
                "intraventricular conduction defect",
                "left atrial enlargement",
                "low qrs voltages in precordial leads",
                "a-flutter/fibrillation w/ complete av block",
                "afib/flutter and ventricular-paced rhythm",
            ],
            is_ptbxl=False,
        )
        self.assertEqual(labels_v4_fixes["HAVB"], 1)
        self.assertEqual(weights_v4_fixes["HAVB"], 1.0)
        self.assertEqual(labels_v4_fixes["IVCD"], 1)
        self.assertEqual(labels_v4_fixes["CD"], 1)
        self.assertEqual(labels_v4_fixes["LAE"], 1)
        self.assertEqual(labels_v4_fixes["HYP"], 1)
        self.assertEqual(labels_v4_fixes["LVOLT"], 1)
        self.assertEqual(labels_v4_fixes["AFIB"], 1)
        self.assertEqual(labels_v4_fixes["AFLT"], 1)
        self.assertEqual(labels_v4_fixes["PACE"], 1)

        # LVOLT isolado é eixo `form` puro (não contamina superclasses nem zera NORM)
        labels_lvolt_only, _ = map_exam_statements(
            ["normal ecg", "low qrs voltages in limb leads"], is_ptbxl=False
        )
        self.assertEqual(labels_lvolt_only["LVOLT"], 1)
        self.assertEqual(labels_lvolt_only["NORM"], 1)
        self.assertEqual(labels_lvolt_only["STTC"], 0)
        self.assertEqual(labels_lvolt_only["HYP"], 0)

        # infarction (com sufixo), anterior fascicular block sem "left", sinus arrhythmia, SVT
        labels_v3, _ = map_exam_statements(
            [
                "inferior infarction - age undetermined",
                "left axis deviation - anterior fascicular block",
                "sinus arrhythmia",
                "supraventricular tachycardia",
                "lateral st changes are nonspecific",
                "tall t waves - consider acute ischemia or hyperkalemia",
            ],
            is_ptbxl=False,
        )
        self.assertEqual(labels_v3["IMI"], 1)
        self.assertEqual(labels_v3["MI"], 1)
        self.assertEqual(labels_v3["LAFB"], 1)
        self.assertEqual(labels_v3["SR"], 1)
        self.assertEqual(labels_v3["SVT"], 1)
        self.assertEqual(labels_v3["STTC"], 1)

        # voltage criteria e prolonged pr isolado não ativam LVH/1AVB (simetria com VCLVH/LPR)
        labels_sym, _ = map_exam_statements(
            [
                "voltage criteria for left ventricular hypertrophy",
                "prolonged pr interval",
            ],
            is_ptbxl=False,
        )
        self.assertEqual(labels_sym["LVH"], 0)
        self.assertEqual(labels_sym["HYP"], 0)
        self.assertEqual(labels_sym["1AVB"], 0)
        self.assertEqual(labels_sym["CD"], 0)

        # PACE com "no further analysis" mascara classes não ativadas, mantendo PACE=1 e NORM=0
        labels_pace_nfa, weights_pace_nfa = map_exam_statements(
            ["pacemaker rhythm - no further analysis"], is_ptbxl=False
        )
        self.assertEqual(labels_pace_nfa["PACE"], 1)
        self.assertEqual(weights_pace_nfa["PACE"], 1.0)
        self.assertEqual(labels_pace_nfa["NORM"], 0)
        self.assertEqual(weights_pace_nfa["NORM"], 1.0)
        self.assertEqual(labels_pace_nfa["MI"], 0)
        self.assertEqual(weights_pace_nfa["MI"], 0.0)
        self.assertEqual(weights_pace_nfa["STTC"], 0.0)
        self.assertEqual(weights_pace_nfa["AFIB"], 0.0)

        # borderline ecg sem patologia nem abnormal ecg mascara NORM
        labels_bord, weights_bord = map_exam_statements(
            ["sinus rhythm", "borderline ecg", "left axis deviation"], is_ptbxl=False
        )
        self.assertEqual(labels_bord["SR"], 1)
        self.assertEqual(labels_bord["NORM"], 0)
        self.assertEqual(weights_bord["NORM"], 0.0)

        # abnormal ecg e summary: abnormal mantêm NORM=0 com peso 1.0
        for abn_stmt in ("abnormal ecg", "summary: abnormal"):
            labels_abn, weights_abn = map_exam_statements(
                ["sinus rhythm", "borderline ecg", abn_stmt], is_ptbxl=False
            )
            self.assertEqual(labels_abn["NORM"], 0, abn_stmt)
            self.assertEqual(weights_abn["NORM"], 1.0, abn_stmt)

        # complete a-v block, pvcs, pac(s), PACE
        labels_misc, _ = map_exam_statements(
            [
                "complete a-v block",
                "frequent pvcs and pac(s)",
                "pacemaker rhythm - no further analysis",
            ],
            is_ptbxl=False,
        )
        self.assertEqual(labels_misc["HAVB"], 1)
        self.assertEqual(labels_misc["PVC"], 1)
        self.assertEqual(labels_misc["PAC"], 1)
        self.assertEqual(labels_misc["PACE"], 1)

        # posterior infarct no MIMIC vai apenas para MI (não LMI)
        labels_post, _ = map_exam_statements(["posterior infarct"], is_ptbxl=False)
        self.assertEqual(labels_post["MI"], 1)
        self.assertEqual(labels_post["LMI"], 0)

    def test_ontology_hierarchical_conduction_blocks(self) -> None:
        """Valida que bloqueios ativam a superclasse CD."""
        labels, _ = map_exam_statements(
            ["complete left bundle branch block", "first degree av block"],
            is_ptbxl=False,
        )
        self.assertEqual(labels["CLBBB"], 1)
        self.assertEqual(labels["1AVB"], 1)
        self.assertEqual(labels["CD"], 1)

    def test_build_processed_labels_ndarray_and_likelihood(self) -> None:
        """Valida build_processed_labels com list() -> np.ndarray do DuckDB e likelihood."""
        with tempfile.TemporaryDirectory() as tmp_dir:
            db_path = Path(tmp_dir) / "test.duckdb"
            con = duckdb.connect(str(db_path))
            create_schema(con)
            con.execute(
                "INSERT INTO patients VALUES ('p1', 'ptbxl', '1', 60, 'M'), "
                "('m1', 'mimic', '2', 70, 'F')"
            )
            con.execute(
                "INSERT INTO ecg_records VALUES "
                "('e1', 'p1', 'ptbxl', '1', NULL, 500, 5000, 10.0, 1, 'train', 'a.hea'), "
                "('e2', 'm1', 'mimic', '2', NULL, 500, 5000, 10.0, 1, 'train', 'b.hea')"
            )
            con.execute(
                "INSERT INTO ecg_labels VALUES "
                "(1, 'e1', 'ptbxl', 'AMI', 'anterior MI', 'MI', 'AMI', NULL, TRUE, 50.0), "
                "(2, 'e1', 'ptbxl', 'SR', 'sinus rhythm', NULL, NULL, NULL, FALSE, 0.0), "
                "(3, 'e2', 'mimic', 'PACER', 'pacemaker rhythm', NULL, NULL, NULL, FALSE, 100.0)"
            )
            # Simula tabela legada sem label_pace para testar recriação automática
            con.execute(
                "CREATE TABLE ecg_processed_labels (ecg_uid VARCHAR PRIMARY KEY, label_norm INTEGER)"
            )
            con.close()

            inserted = build_processed_labels(db_path=db_path, batch_size=10)
            self.assertEqual(inserted, 2)

            con = duckdb.connect(str(db_path), read_only=True)
            row_ptb = con.execute(
                "SELECT is_supervised_target, label_ami, weight_ami, label_sr, weight_sr, "
                "label_havb, weight_havb FROM ecg_processed_labels WHERE ecg_uid='e1'"
            ).fetchone()
            row_mimic = con.execute(
                "SELECT is_supervised_target, label_pace, weight_lvolt "
                "FROM ecg_processed_labels WHERE ecg_uid='e2'"
            ).fetchone()
            con.close()

            self.assertEqual(row_ptb, (True, 1, 0.5, 1, 1.0, 0, 1.0))
            self.assertEqual(row_mimic, (True, 1, 1.0))

    def test_masked_loss_and_metrics(self) -> None:
        """Valida máscara weight=0.0 na loss/métricas e estratificação U-Ignore (weight==1.0)."""
        raw = torch.tensor([[10.0, 2.0], [100.0, 4.0]])
        weights = torch.tensor([[0.0, 1.0], [0.0, 1.0]])
        loss = compute_masked_weighted_loss(raw, weights)
        self.assertAlmostEqual(float(loss.item()), 3.0, places=5)

        y_true = np.array([[0, 0], [0, 1], [0, 1], [0, 0]], dtype=np.float32)
        y_prob = np.array(
            [[0.9, 0.1], [0.9, 0.9], [0.9, 0.3], [0.9, 0.2]], dtype=np.float32
        )
        # Amostra 2 de MI é incerta (w=0.5) e errada; amostra 1 é categórica (w=1.0) e certa
        sw = np.array(
            [[0.0, 1.0], [0.0, 1.0], [0.0, 0.5], [0.0, 1.0]], dtype=np.float32
        )

        auc = compute_multilabel_macro_auc(y_true, y_prob, sample_weights=sw)
        self.assertAlmostEqual(auc, 1.0, places=5)

        detailed = compute_detailed_multilabel_metrics(
            y_true,
            y_prob,
            thresholds=0.5,
            class_names=("LVOLT", "MI"),
            sample_weights=sw,
        )
        self.assertEqual(detailed["global"]["evaluated_classes"], 1)
        self.assertFalse(detailed["per_class"][0]["evaluated"])
        self.assertIsNone(detailed["per_class"][0]["roc_auc"])
        self.assertEqual(detailed["per_class"][0]["axis"], "form")
        self.assertEqual(detailed["per_class"][0]["snomed_ct"], "251146004")
        self.assertEqual(detailed["per_class"][1]["axis"], "diagnostic_superclass")
        self.assertEqual(detailed["per_class"][1]["snomed_ct"], "164865005")
        # Estratificação U-Ignore (CheXpert): separa positivos certos (1) vs incertos (1)
        self.assertEqual(detailed["per_class"][1]["certain_positives"], 1)
        self.assertEqual(detailed["per_class"][1]["uncertain_positives"], 1)
        self.assertAlmostEqual(
            detailed["per_class"][1]["uncertain_ratio"], 0.5, places=5
        )
        self.assertAlmostEqual(detailed["per_class"][1]["certain_f1"], 1.0, places=5)
        self.assertAlmostEqual(detailed["global"]["certain_macro_f1"], 1.0, places=5)
        # Com limiar padrão (10), MI (2 positivos) é marcado como low_support
        self.assertTrue(detailed["per_class"][1]["low_support"])
        self.assertEqual(detailed["global"]["low_support_classes"], ["MI"])
        self.assertEqual(detailed["global"]["reliable_evaluated_classes"], 0)
        self.assertIsNone(detailed["global"]["reliable_macro_roc_auc"])

    def test_duckdb_processed_labels_table(self) -> None:
        """Valida que a tabela ecg_processed_labels existe e possui as colunas obrigatórias."""
        if not DEFAULT_DB_PATH.exists():
            return

        con = duckdb.connect(str(DEFAULT_DB_PATH), read_only=True)
        row = con.execute("SELECT count(*) FROM ecg_processed_labels").fetchone()
        self.assertIsNotNone(row)
        assert row is not None
        count = row[0]
        self.assertGreater(
            count, 0, "A tabela ecg_processed_labels não deve estar vazia"
        )

        cols = [
            col[0] for col in con.execute("DESCRIBE ecg_processed_labels").fetchall()
        ]
        self.assertIn("ecg_uid", cols)
        self.assertIn("split", cols)
        self.assertIn("is_supervised_target", cols)
        self.assertIn("label_norm", cols)
        self.assertIn("label_mi", cols)
        self.assertIn("weight_ami", cols)
        self.assertIn("weight_clbbb", cols)
        con.close()

    def test_h5_export_structure(self) -> None:
        """Valida a estrutura física do contêiner HDF5 gerado."""
        h5_path = PROCESSED_DATA_DIR / "test.h5"
        if not h5_path.exists():
            return

        with h5py.File(str(h5_path), "r") as f:
            self.assertIn("signals", f)
            self.assertIn("labels", f)
            self.assertIn("weights", f)
            self.assertIn("ecg_uids", f)

            ds_sig = f["signals"]
            ds_lbl = f["labels"]
            ds_wgh = f["weights"]
            ds_uid = f["ecg_uids"]

            assert isinstance(ds_sig, h5py.Dataset)
            assert isinstance(ds_lbl, h5py.Dataset)
            assert isinstance(ds_wgh, h5py.Dataset)
            assert isinstance(ds_uid, h5py.Dataset)

            n_records = ds_sig.shape[0]
            self.assertEqual(ds_lbl.shape[0], n_records)
            self.assertEqual(ds_wgh.shape[0], n_records)
            self.assertEqual(ds_uid.shape[0], n_records)

            if n_records > 0:
                if ds_lbl.shape[1] != NUM_CLASSES:
                    self.skipTest(
                        f"test.h5 legado em disco ({ds_lbl.shape[1]} classes != {NUM_CLASSES}); "
                        "regenere os rótulos HDF5 após atualizar a ontologia."
                    )
                self.assertEqual(ds_sig.shape[1:], (5000, 12))
                self.assertEqual(ds_lbl.shape[1], NUM_CLASSES)
                self.assertEqual(ds_wgh.shape[1], NUM_CLASSES)
                self.assertIn(ds_sig.dtype, (np.float32, np.float16, np.int16))
                self.assertEqual(ds_lbl.dtype, np.float32)

    def test_h5_compact_dtypes_dataset_roundtrip(self) -> None:
        """Valida que float16 e int16 escalado carregam em mV float32 no CardioECGDataset."""
        from data.exporter_h5 import (
            _encode_signal_array,
            append_arrays_to_h5,
            init_or_open_h5,
        )

        rng = np.random.default_rng(7)
        ref_sig = rng.normal(0.0, 0.5, size=(5000, 12)).astype(np.float32)
        labels = np.zeros((1, len(TARGET_CLASSES)), dtype=np.float32)
        labels[0, 0] = 1.0
        weights = np.ones((1, len(TARGET_CLASSES)), dtype=np.float32)

        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_path = Path(tmp_dir)
            for dtype_name, atol in [("float16", 2e-3), ("int16", 1e-3)]:
                split_name = f"tmp_{dtype_name}"
                h5_path = tmp_path / f"{split_name}.h5"
                with init_or_open_h5(
                    h5_path=h5_path,
                    chunk_size=1,
                    signal_dtype=dtype_name,
                    compression="lzf" if dtype_name == "int16" else None,
                    shuffle=dtype_name == "int16",
                ) as f:
                    encoded = _encode_signal_array(ref_sig, dtype_name)[None, ...]
                    append_arrays_to_h5(f, encoded, labels, weights, ["uid_0"])

                ds = CardioECGDataset(split=split_name, processed_dir=tmp_path)
                sig_t, lbl_t, wgt_t = ds[0]
                ds.close()

                self.assertEqual(sig_t.dtype, torch.float32)
                self.assertEqual(sig_t.shape, (12, 5000))
                self.assertEqual(lbl_t.shape, (len(TARGET_CLASSES),))
                self.assertEqual(wgt_t.shape, (len(TARGET_CLASSES),))
                max_err = float(
                    torch.max(torch.abs(sig_t - torch.from_numpy(ref_sig.T))).item()
                )
                self.assertLess(max_err, atol)

    def test_clean_measurements_smoke(self) -> None:
        """Smoke test para o módulo de medições fisiológicas."""
        df_dummy = pd.DataFrame(
            {
                "study_id": [1],
                "rr_interval": [800.0],
                "p_onset": [40.0],
                "p_end": [120.0],
                "qrs_onset": [200.0],
                "qrs_end": [290.0],
                "t_end": [600.0],
                "qrs_axis": [30.0],
                "t_axis": [40.0],
            }
        )
        cleaned = clean_machine_measurements(df_dummy)
        self.assertIn("heart_rate_bpm", cleaned.columns)
        self.assertEqual(cleaned["heart_rate_bpm"].iloc[0], 75.0)
        self.assertEqual(cleaned["is_technically_valid"].iloc[0], 1)

    def test_pytorch_dataset_loading(self) -> None:
        """Valida a leitura do CardioECGDataset a partir do contêiner HDF5."""
        h5_path = PROCESSED_DATA_DIR / "test.h5"
        if not h5_path.exists():
            return

        ds = CardioECGDataset(split="test")
        self.assertGreater(len(ds), 0)
        sig, lbl, wgt = ds[0]
        if lbl.shape != (NUM_CLASSES,):
            self.skipTest(
                f"test.h5 legado em disco ({lbl.shape[0]} classes != {NUM_CLASSES}); "
                "regenere os rótulos HDF5 após atualizar a ontologia."
            )
        self.assertEqual(sig.shape, (12, 5000))
        self.assertEqual(lbl.shape, (NUM_CLASSES,))
        self.assertEqual(wgt.shape, (NUM_CLASSES,))
        self.assertEqual(sig.dtype, torch.float32)
        self.assertEqual(lbl.dtype, torch.float32)
        self.assertEqual(wgt.dtype, torch.float32)

        # Testa a padronização Z-score por derivação
        ds_std = CardioECGDataset(
            split="test", standardize=True, standardize_mode="per_lead"
        )
        sig_std, _, _ = ds_std[0]
        # Média próxima a 0 e desvio padrão próximo a 1 em cada uma das 12 derivações
        lead_means = sig_std.mean(dim=-1)
        lead_stds = sig_std.std(dim=-1)
        self.assertTrue(
            torch.allclose(lead_means, torch.zeros_like(lead_means), atol=1e-3)
        )
        self.assertTrue(
            torch.allclose(lead_stds, torch.ones_like(lead_stds), atol=1e-2)
        )

    def test_signal_resampling(self) -> None:
        """Valida que registros com frequências distintas (ex: 100 Hz e 1000 Hz) são convertidos para 5000 amostras a 500 Hz."""
        # Simula ECG de 100 Hz (10 segundos = 1000 amostras)
        sig_100hz = np.ones((1000, 12), dtype=np.float32)
        res_500hz = resample_ecg_signal(
            sig_100hz, orig_fs=100.0, target_fs=500.0, target_samples=5000
        )
        self.assertEqual(res_500hz.shape, (5000, 12))
        self.assertEqual(res_500hz.dtype, np.float32)

        # Simula ECG de 1000 Hz (10 segundos = 10000 amostras)
        sig_1000hz = np.ones((10000, 12), dtype=np.float32)
        res_down = resample_ecg_signal(
            sig_1000hz, orig_fs=1000.0, target_fs=500.0, target_samples=5000
        )
        self.assertEqual(res_down.shape, (5000, 12))

    def test_signal_nonfinite_interpolation(self) -> None:
        """Valida a robustez contra valores não finitos (+inf, -inf, nan) e detecção de saturação mecânica."""
        sig = np.random.randn(5000, 12).astype(np.float32)
        # Injeta 50 amostras (1%) com inf e nan na derivação 0
        sig[10:30, 0] = np.nan
        sig[100:120, 0] = np.inf
        sig[200:210, 0] = -np.inf

        cleaned, is_valid = interpolate_missing_and_validate(sig)
        self.assertTrue(is_valid)
        self.assertTrue(np.all(np.isfinite(cleaned)))
        self.assertFalse(np.isnan(cleaned).any())

        # Injeta excesso de não finitos (> 5%) para garantir rejeição
        bad_sig = np.random.randn(5000, 12).astype(np.float32)
        bad_sig[:500, 1] = np.nan  # 10%
        _, is_bad_valid = interpolate_missing_and_validate(bad_sig)
        self.assertFalse(is_bad_valid)


if __name__ == "__main__":
    unittest.main()
