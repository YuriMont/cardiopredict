"""Testes unitários para o módulo de Explicabilidade (XAI) em ECG 12 Derivações.

Executa rapidamente em CPU usando instâncias compactas de `ECGMLP`, `ECGResNet1D`,
`ECGMamba1D` e modelos sintéticos lineares com gabarito exato conhecido, sem
depender de checkpoints ou contêineres HDF5 em disco.
"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

SRC_DIR = Path(__file__).resolve().parent.parent / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

import numpy as np
import plotly.graph_objects as go
import torch
from matplotlib.figure import Figure
from torch import nn

from core.constants import NUM_CLASSES
from models import ECGMLP, ECGHybridResNetMambaMLP, ECGMamba1D, ECGResNet1D
from xai import (
    ECGExplainer,
    canonical_model_key,
    create_ecg_xai_matplotlib_figure,
    create_model_comparison_matplotlib_figure,
    evaluate_anatomical_consistency,
    evaluate_lead_faithfulness,
    evaluate_temporal_faithfulness,
    figure_to_png_bytes,
    plot_ecg_xai_plotly,
    plot_faithfulness_curves_plotly,
    plot_lead_importance_plotly,
    resolve_checkpoint_path,
    safe_pearson,
    safe_spearman,
)


class _SyntheticLeadTimeModel(nn.Module):
    """Modelo linear sintético que depende exclusivamente da derivação II [100:200]."""

    def __init__(self, num_classes: int = NUM_CLASSES) -> None:
        super().__init__()
        self.num_classes = num_classes
        self.scale = nn.Parameter(torch.tensor(4.0))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Classe IMI (índice 13 em TARGET_CLASSES) ativada pela derivação II (idx=1) em [100:200]
        batch_size = x.shape[0]
        logits = torch.zeros(
            (batch_size, self.num_classes), device=x.device, dtype=x.dtype
        )
        active_window = x[:, 1, 100:200].mean(dim=-1)
        logits[:, 13] = self.scale * active_window
        return logits


class TestXAIEngine(unittest.TestCase):
    """Valida Grad-CAM 1D, Integrated Gradients e Lead Occlusion nos 4 modelos."""

    def setUp(self) -> None:
        torch.manual_seed(42)
        self.seq_len = 512
        self.signal = torch.randn(12, self.seq_len, dtype=torch.float32)

        self.mlp = ECGMLP(
            in_channels=12,
            num_classes=NUM_CLASSES,
            pool_size=32,
            hidden_dims=(32, 16),
            dropout=0.0,
        )
        self.resnet = ECGResNet1D(
            in_channels=12,
            num_classes=NUM_CLASSES,
            base_channels=8,
            layers=(1, 1, 1, 1),
            kernel_size=5,
            dropout=0.0,
            use_se=True,
        )
        self.mamba = ECGMamba1D(
            in_channels=12,
            num_classes=NUM_CLASSES,
            d_model=16,
            n_layers=1,
            d_state=4,
            expand=2,
            n_heads=2,
            conv_kernel=4,
            patch_kernel=8,
            patch_stride=4,
            dropout=0.0,
            chunk_size=16,
        )
        self.hybrid = ECGHybridResNetMambaMLP(
            in_channels=12,
            num_classes=NUM_CLASSES,
            base_channels=8,
            resnet_layers=(1, 1),
            kernel_size=5,
            use_se=True,
            d_model=16,
            n_mamba_layers=1,
            d_state=4,
            expand=2,
            n_heads=2,
            conv_kernel=4,
            chunk_size=16,
            mlp_hidden_dims=(32, 16),
            use_resnet_skip=True,
            dropout=0.0,
        )

    def test_gradcam_resnet_and_mamba(self) -> None:
        """Grad-CAM 1D deve gerar mapa temporal válido em [0, 1] para ResNet, Mamba e Hybrid."""
        for model in (self.resnet, self.mamba, self.hybrid):
            explainer = ECGExplainer(model, device=torch.device("cpu"))
            self.assertTrue(explainer.supports_gradcam)

            res = explainer.gradcam_1d(self.signal, class_target="MI")
            self.assertEqual(res.method, "gradcam")
            self.assertEqual(res.class_name, "MI")
            self.assertIsNotNone(res.temporal_importance)
            assert res.temporal_importance is not None
            self.assertEqual(res.temporal_importance.shape, (self.seq_len,))
            self.assertTrue(np.all(np.isfinite(res.temporal_importance)))
            self.assertGreaterEqual(float(res.temporal_importance.min()), 0.0)
            self.assertLessEqual(float(res.temporal_importance.max()), 1.0 + 1e-6)
            self.assertIsNone(res.lead_importance)
            self.assertTrue(res.metadata.get("is_temporal_only"))

    def test_gradcam_rejects_mlp(self) -> None:
        """ECGMLP não tem mapa temporal pós-flatten e deve rejeitar Grad-CAM 1D."""
        explainer = ECGExplainer(self.mlp, device=torch.device("cpu"))
        self.assertFalse(explainer.supports_gradcam)
        self.assertNotIn("gradcam", explainer.supported_methods)
        with self.assertRaises(TypeError):
            explainer.gradcam_1d(self.signal, class_target="MI")

    def test_hybrid_gradcam_custom_resnet_layer_and_aliases(self) -> None:
        """Valida Grad-CAM 1D em estágio ResNet do híbrido, oclusão e aliases XAI."""
        explainer = ECGExplainer(self.hybrid, device=torch.device("cpu"))
        res_gc = explainer.gradcam_1d(
            self.signal,
            class_target="MI",
            target_layer=self.hybrid.resnet_stages[-1],
            sequence_first=False,
        )
        assert res_gc.temporal_importance is not None
        self.assertEqual(res_gc.temporal_importance.shape, (self.seq_len,))
        self.assertTrue(np.all(np.isfinite(res_gc.temporal_importance)))

        res_occ = explainer.lead_occlusion(self.signal, class_target="MI")
        assert res_occ.lead_importance is not None
        self.assertEqual(res_occ.lead_importance.shape, (12,))
        self.assertAlmostEqual(float(res_occ.lead_importance.sum()), 1.0, places=4)

        for alias in ("hybrid", "ECGHybridResNetMambaMLP", "resnet_mamba_mlp"):
            self.assertEqual(canonical_model_key(alias), "hybrid")
        self.assertEqual(resolve_checkpoint_path("hybrid").name, "ecghybrid_best.pt")

    def test_integrated_gradients_all_three_models(self) -> None:
        """Integrated Gradients deve produzir mapas (12, L) finitos e coerentes nos 4 modelos."""
        for model in (self.mlp, self.resnet, self.mamba, self.hybrid):
            explainer = ECGExplainer(model, device=torch.device("cpu"))
            res = explainer.integrated_gradients(
                self.signal, class_target="MI", n_steps=16, step_batch_size=8
            )
            self.assertEqual(res.method, "integrated_gradients")
            self.assertIsNotNone(res.attribution_map)
            self.assertIsNotNone(res.temporal_importance)
            self.assertIsNotNone(res.lead_importance)
            self.assertIsNotNone(res.lead_signed_scores)

            assert res.attribution_map is not None
            assert res.temporal_importance is not None
            assert res.lead_importance is not None

            self.assertEqual(res.attribution_map.shape, (12, self.seq_len))
            self.assertEqual(res.temporal_importance.shape, (self.seq_len,))
            self.assertEqual(res.lead_importance.shape, (12,))
            self.assertTrue(np.all(np.isfinite(res.attribution_map)))
            self.assertAlmostEqual(float(res.lead_importance.sum()), 1.0, places=4)
            self.assertIn("convergence_delta", res.metadata)

    def test_integrated_gradients_completeness_axiom(self) -> None:
        """Em modelo linear sintético, IG deve satisfazer o axioma de completude com erro ~0."""
        lin_model = _SyntheticLeadTimeModel()
        sig = torch.zeros(12, 400, dtype=torch.float32)
        sig[1, 100:200] = 1.5  # Derivação II ativa na janela [100:200]

        explainer = ECGExplainer(lin_model, device=torch.device("cpu"))
        res = explainer.integrated_gradients(sig, class_target="IMI", n_steps=20)
        self.assertLess(float(res.metadata["convergence_delta"]), 1e-4)
        assert res.lead_importance is not None
        self.assertGreater(float(res.lead_importance[1]), 0.99)

    def test_lead_occlusion_exact_counterfactual_match(self) -> None:
        """Lead Occlusion deve bater exatamente com o zeramento manual de cada derivação."""
        explainer = ECGExplainer(self.resnet, device=torch.device("cpu"))
        res = explainer.lead_occlusion(self.signal, class_target="MI")
        self.assertIsNotNone(res.lead_importance)
        self.assertIsNotNone(res.lead_signed_scores)
        assert res.lead_signed_scores is not None

        # Compara manualmente a derivação 0 e a derivação 7
        with torch.no_grad():
            orig_p = float(
                torch.sigmoid(self.resnet(self.signal.unsqueeze(0))[0, 1]).item()
            )
            for lead_idx in (0, 7):
                masked = self.signal.clone()
                masked[lead_idx, :] = 0.0
                occ_p = float(
                    torch.sigmoid(self.resnet(masked.unsqueeze(0))[0, 1]).item()
                )
                self.assertAlmostEqual(
                    float(res.lead_signed_scores[lead_idx]),
                    orig_p - occ_p,
                    places=5,
                )

    def test_faithfulness_and_anatomical_plausibility(self) -> None:
        """Métricas de fidelidade e plausibilidade anatômica devem premiar atribuições exatas."""
        lin_model = _SyntheticLeadTimeModel()
        sig = torch.zeros(12, 400, dtype=torch.float32)
        sig[1, 100:200] = 2.0  # Derivação II (território inferior IMI)

        explainer = ECGExplainer(lin_model, device=torch.device("cpu"))
        res = explainer.integrated_gradients(sig, class_target="IMI", n_steps=16)
        assert res.temporal_importance is not None
        assert res.lead_importance is not None

        tf = evaluate_temporal_faithfulness(
            explainer=explainer,
            signal=sig,
            class_target="IMI",
            temporal_importance=res.temporal_importance,
            n_segments=20,
            n_steps=10,
            seed=42,
        )
        lf = evaluate_lead_faithfulness(
            explainer=explainer,
            signal=sig,
            class_target="IMI",
            lead_importance=res.lead_importance,
            seed=42,
        )

        self.assertGreater(tf.insertion_auc, tf.deletion_auc)
        self.assertGreater(tf.net_gain_vs_random, 0.0)
        self.assertGreater(lf.insertion_auc, lf.deletion_auc)
        self.assertGreater(lf.net_gain_vs_random, 0.0)
        # Extremos deduplicados: Deletion(0) == Insertion(1) == RandomDel(0) e Deletion(1) == Insertion(0)
        self.assertAlmostEqual(
            float(tf.deletion_probs[0]), float(tf.random_deletion_probs[0]), places=6
        )
        self.assertAlmostEqual(
            float(tf.deletion_probs[-1]), float(tf.insertion_probs[0]), places=6
        )
        self.assertAlmostEqual(
            float(lf.deletion_probs[0]), float(lf.insertion_probs[-1]), places=6
        )
        # Determinismo do baseline multi-trial com a mesma seed
        lf_repeat = evaluate_lead_faithfulness(
            explainer=explainer,
            signal=sig,
            class_target="IMI",
            lead_importance=res.lead_importance,
            seed=42,
            n_random_trials=5,
        )
        self.assertTrue(
            np.allclose(lf.random_deletion_probs, lf_repeat.random_deletion_probs)
        )

        anat = evaluate_anatomical_consistency("IMI", res.lead_importance)
        self.assertIsNotNone(anat)
        assert anat is not None
        self.assertGreater(float(anat["territory_mass"]), 0.99)
        self.assertTrue(anat["top1_hit"])
        self.assertTrue(anat["top3_hit_any"])

    def test_correlation_helpers(self) -> None:
        """Correlações seguras devem retornar None para vetores constantes e ±1 para monotônicos."""
        a = np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float32)
        b = np.array([2.0, 4.0, 6.0, 8.0], dtype=np.float32)
        c = np.ones(4, dtype=np.float32)

        self.assertAlmostEqual(safe_pearson(a, b) or 0.0, 1.0, places=6)
        self.assertAlmostEqual(safe_spearman(a, -b) or 0.0, -1.0, places=6)
        self.assertIsNone(safe_pearson(a, c))
        self.assertIsNone(safe_spearman(a, c))

    def test_visualizations_plotly_and_matplotlib(self) -> None:
        """Builders Plotly e Matplotlib (300 DPI PNG) devem renderizar sem erros."""
        exp_resnet = ECGExplainer(self.resnet, device=torch.device("cpu"))
        exp_mlp = ECGExplainer(self.mlp, device=torch.device("cpu"))

        res_gc = exp_resnet.gradcam_1d(self.signal, class_target="MI")
        res_ig = exp_resnet.integrated_gradients(
            self.signal, class_target="MI", n_steps=8
        )
        res_mlp_ig = exp_mlp.integrated_gradients(
            self.signal, class_target="MI", n_steps=8
        )

        sig_np = self.signal.numpy()
        fig_plotly = plot_ecg_xai_plotly(sig_np, res_ig, fs=500.0, duration_sec=1.0)
        self.assertIsInstance(fig_plotly, go.Figure)

        fig_leads = plot_lead_importance_plotly(res_ig)
        self.assertIsInstance(fig_leads, go.Figure)

        assert res_gc.temporal_importance is not None
        tf = evaluate_temporal_faithfulness(
            exp_resnet,
            self.signal,
            "MI",
            res_gc.temporal_importance,
            n_segments=10,
            n_steps=5,
        )
        fig_faith = plot_faithfulness_curves_plotly(tf)
        self.assertIsInstance(fig_faith, go.Figure)

        mpl_fig = create_ecg_xai_matplotlib_figure(
            sig_np, res_ig, fs=500.0, duration_sec=1.0, exam_label="TEST_001"
        )
        self.assertIsInstance(mpl_fig, Figure)
        png_bytes = figure_to_png_bytes(mpl_fig, dpi=100)
        self.assertTrue(png_bytes.startswith(b"\x89PNG"))

        cmp_fig = create_model_comparison_matplotlib_figure(
            sig_np,
            {"mlp": res_mlp_ig, "resnet": res_ig},
            lead_idx=1,
            fs=500.0,
            duration_sec=1.0,
            exam_label="TEST_001",
        )
        self.assertIsInstance(cmp_fig, Figure)
        self.assertTrue(figure_to_png_bytes(cmp_fig, dpi=100).startswith(b"\x89PNG"))

        # Borda final do traçado: `start_sec` além do fim / `duration_sec=0` garante >= 2 amostras
        fig_edge = plot_ecg_xai_plotly(
            sig_np, res_ig, fs=500.0, start_sec=99.0, duration_sec=0.0
        )
        self.assertIsInstance(fig_edge, go.Figure)
        mpl_edge = create_ecg_xai_matplotlib_figure(
            sig_np, res_ig, fs=500.0, start_sec=99.0, duration_sec=0.0
        )
        self.assertIsInstance(mpl_edge, Figure)
        self.assertTrue(figure_to_png_bytes(mpl_edge, dpi=80).startswith(b"\x89PNG"))

        # Fallback seguro quando `optimal_thresholds` tem menos classes que o modelo
        exp_short_th = ECGExplainer(
            self.resnet,
            device=torch.device("cpu"),
            optimal_thresholds=np.array([0.4], dtype=np.float32),
        )
        pred_short = exp_short_th.predict(self.signal)
        self.assertEqual(len(pred_short["thresholds"]), NUM_CLASSES)
        self.assertAlmostEqual(float(pred_short["thresholds"][0]), 0.4, places=5)
        self.assertAlmostEqual(float(pred_short["thresholds"][1]), 0.5, places=5)
        res_short = exp_short_th.lead_occlusion(self.signal, class_target="MI")
        self.assertAlmostEqual(res_short.threshold, 0.5, places=5)


if __name__ == "__main__":
    unittest.main()
