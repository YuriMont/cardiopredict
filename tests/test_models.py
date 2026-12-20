"""Testes automatizados das arquiteturas de modelos de Deep Learning."""

from __future__ import annotations

import unittest

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from core.constants import NUM_CLASSES
from models import (
    ECGMLP,
    ECGHybridResNetMambaMLP,
    ECGMamba1D,
    ECGResNet1D,
    compute_multilabel_macro_auc,
    get_model,
    load_model_from_checkpoint,
    run_hybrid_tuning,
    run_mamba_tuning,
    run_mlp_tuning,
    run_resnet_tuning,
)


class TestECGMLP(unittest.TestCase):
    """Suíte de validação da arquitetura ECGMLP."""

    def setUp(self) -> None:
        """Fixa sementes pseudoaleatórias para determinismo nos testes."""
        torch.manual_seed(42)

    def test_mlp_output_shape(self) -> None:
        """Verifica se o formato de saída é estritamente (Batch, num_classes)."""
        model = ECGMLP(in_channels=12, num_classes=30, pool_size=100)
        model.eval()

        for batch_size in (1, 4, 8):
            dummy_input = torch.randn(batch_size, 12, 5000)
            with torch.no_grad():
                output = model(dummy_input)

            self.assertEqual(output.shape, (batch_size, 30))
            self.assertTrue(torch.isfinite(output).all())

    def test_mlp_variable_sequence_length(self) -> None:
        """Valida que o pooling adaptativo aceita qualquer comprimento temporal de sinal."""
        model = ECGMLP(in_channels=12, num_classes=30, pool_size=100)
        model.eval()

        for seq_len in (2500, 5000, 7500, 10000):
            dummy_input = torch.randn(2, 12, seq_len)
            with torch.no_grad():
                output = model(dummy_input)

            self.assertEqual(output.shape, (2, 30))

    def test_mlp_backward_pass(self) -> None:
        """Garante convergência e gradientes finitos com BCEWithLogitsLoss."""
        model = ECGMLP(in_channels=12, num_classes=30, pool_size=100)
        model.train()

        criterion = nn.BCEWithLogitsLoss()
        optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

        dummy_input = torch.randn(4, 12, 5000)
        dummy_targets = torch.randint(0, 2, (4, 30)).float()

        optimizer.zero_grad()
        logits = model(dummy_input)
        loss = criterion(logits, dummy_targets)

        self.assertTrue(torch.isfinite(loss))
        loss.backward()

        for name, param in model.named_parameters():
            if param.requires_grad:
                self.assertIsNotNone(
                    param.grad, f"Gradiente nulo para parâmetro '{name}'."
                )
                assert param.grad is not None
                self.assertTrue(
                    torch.isfinite(param.grad).all(),
                    f"Gradiente com NaN/Inf encontrado em '{name}'.",
                )

        optimizer.step()

    def test_mlp_custom_parameters(self) -> None:
        """Valida inicialização com parâmetros customizados."""
        custom_model = ECGMLP(
            in_channels=8,
            num_classes=5,
            pool_size=50,
            hidden_dims=(128, 64),
            dropout=0.1,
        )
        custom_model.eval()

        dummy_input = torch.randn(3, 8, 2500)
        with torch.no_grad():
            output = custom_model(dummy_input)

        self.assertEqual(output.shape, (3, 5))

    def test_mlp_invalid_input_shape_raises(self) -> None:
        """Assegura lançamento de exceção para tensores com dimensões incompatíveis."""
        model = ECGMLP(in_channels=12, num_classes=30)

        # 2D em vez de 3D
        with self.assertRaises(ValueError):
            model(torch.randn(4, 5000))

        # Número incorreto de canais (ex: 6 em vez de 12)
        with self.assertRaises(ValueError):
            model(torch.randn(4, 6, 5000))

    def test_get_model_factory(self) -> None:
        """Verifica a fábrica get_model."""
        model = get_model("mlp", in_channels=12, num_classes=30)
        self.assertIsInstance(model, ECGMLP)

        # Case insensitive
        model_upper = get_model("MLP", in_channels=12, num_classes=30)
        self.assertIsInstance(model_upper, ECGMLP)

        with self.assertRaises(ValueError):
            get_model("modelo_inexistente")

    def test_compute_multilabel_macro_auc(self) -> None:
        """Verifica o cálculo da métrica clínica Macro ROC-AUC."""
        y_true = np.array(
            [
                [1, 0, 1],
                [0, 1, 0],
                [1, 0, 0],
                [0, 1, 1],
            ]
        )
        # Previsões perfeitas
        perfect_scores = np.array(
            [
                [0.9, 0.1, 0.8],
                [0.2, 0.8, 0.1],
                [0.8, 0.2, 0.3],
                [0.1, 0.9, 0.7],
            ]
        )
        auc = compute_multilabel_macro_auc(y_true, perfect_scores)
        self.assertAlmostEqual(auc, 1.0, places=4)

    def test_run_mlp_tuning_smoke(self) -> None:
        """Executa um teste rápido (smoke test) de 2 trials da busca bayesiana Optuna."""
        inputs = torch.randn(8, 12, 1000)
        targets = torch.randint(0, 2, (8, NUM_CLASSES)).float()

        dataset = TensorDataset(inputs, targets)
        loader = DataLoader(dataset, batch_size=4)

        study = run_mlp_tuning(
            train_loader=loader,
            val_loader=loader,
            n_trials=2,
            epochs_per_trial=1,
            device=torch.device("cpu"),
        )
        self.assertEqual(len(study.trials), 2)
        self.assertIn("pool_size", study.best_params)
        self.assertIn("hidden_dims", study.best_params)
        self.assertIn("dropout", study.best_params)
        self.assertIn("lr", study.best_params)
        self.assertGreaterEqual(study.best_value, 0.0)

    def test_calibrate_optimal_thresholds_high_range(self) -> None:
        """Valida busca vetorizada de limiares acima de 0.60 (até 0.98)."""
        from models.train import calibrate_optimal_thresholds

        y_true = np.array([[0], [0], [0], [0], [1], [1]], dtype=np.float32)
        y_probs = np.array(
            [[0.20], [0.40], [0.65], [0.75], [0.85], [0.92]], dtype=np.float32
        )
        thresholds = calibrate_optimal_thresholds(y_true, y_probs)
        self.assertEqual(thresholds.shape, (1,))
        self.assertGreater(float(thresholds[0]), 0.75)
        self.assertLessEqual(float(thresholds[0]), 0.85 + 1e-5)

    def test_smoothed_pos_weights_and_augmentation(self) -> None:
        """Valida suavização sqrt de pos_weights e augmentation fisiológico online."""
        from models.tuning import compute_smoothed_pos_weights
        from processing.augmentation import ECGPhysiologicalAugment

        raw_pw = torch.tensor([0.5, 1.0, 4.0, 9.0, 100.0])
        smoothed = compute_smoothed_pos_weights(raw_pw, max_weight=4.0)
        expected = torch.tensor([1.0, 1.0, 2.0, 3.0, 4.0])
        self.assertTrue(torch.allclose(smoothed, expected, atol=1e-6))

        aug = ECGPhysiologicalAugment()
        x = torch.randn(4, 12, 5000)
        aug.train()
        x_train = aug(x)
        self.assertEqual(x_train.shape, x.shape)
        self.assertTrue(torch.isfinite(x_train).all())
        self.assertFalse(torch.equal(x_train, x))

        aug.eval()
        x_eval = aug(x)
        self.assertTrue(torch.equal(x_eval, x))

    def test_detailed_metrics_report_and_formatting(self) -> None:
        """Valida cálculo de métricas detalhadas (PR-AUC, ECE, Brier, 33 classes) e formatação."""
        from models.evaluation import (
            compute_detailed_multilabel_metrics,
            format_detailed_metrics_report,
        )

        y_true = np.array(
            [[1, 0, 1], [0, 1, 0], [1, 0, 0], [0, 1, 1]], dtype=np.float32
        )
        y_prob = np.array(
            [[0.9, 0.1, 0.8], [0.2, 0.8, 0.1], [0.8, 0.2, 0.3], [0.1, 0.9, 0.7]],
            dtype=np.float32,
        )
        detailed = compute_detailed_multilabel_metrics(
            y_true=y_true,
            y_prob=y_prob,
            thresholds=0.5,
            class_names=("NORM", "MI", "AFIB"),
        )
        g = detailed["global"]
        self.assertAlmostEqual(g["macro_roc_auc"], 1.0, places=4)
        self.assertAlmostEqual(g["macro_pr_auc"], 1.0, places=4)
        self.assertAlmostEqual(g["macro_f1"], 1.0, places=4)
        self.assertAlmostEqual(g["macro_balanced_accuracy"], 1.0, places=4)
        self.assertAlmostEqual(g["micro_balanced_accuracy"], 1.0, places=4)
        self.assertAlmostEqual(g["exact_match"], 1.0, places=4)
        self.assertAlmostEqual(g["hamming_loss"], 0.0, places=4)
        self.assertEqual(len(detailed["per_class"]), 3)
        for row in detailed["per_class"]:
            self.assertAlmostEqual(row["balanced_accuracy"], 1.0, places=4)

        # Caso desbalanceado/imperfeito + coluna com classe única (deve retornar None)
        y_true_imb = np.array(
            [[1, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 0]], dtype=np.float32
        )
        y_prob_imb = np.array(
            [[0.9, 0.1, 0.1], [0.2, 0.8, 0.1], [0.1, 0.9, 0.2], [0.1, 0.1, 0.1]],
            dtype=np.float32,
        )
        imb_metrics = compute_detailed_multilabel_metrics(
            y_true=y_true_imb,
            y_prob=y_prob_imb,
            thresholds=0.5,
            class_names=("NORM", "MI", "RARE"),
        )
        # NORM: recall=0.5, spec=1.0 -> 0.75 | MI: recall=1.0, spec=2/3 -> 5/6 | RARE: classe única -> None
        self.assertAlmostEqual(
            imb_metrics["per_class"][0]["balanced_accuracy"], 0.75, places=4
        )
        self.assertAlmostEqual(
            imb_metrics["per_class"][1]["balanced_accuracy"], 5.0 / 6.0, places=4
        )
        self.assertIsNone(imb_metrics["per_class"][2]["balanced_accuracy"])
        self.assertAlmostEqual(
            imb_metrics["global"]["macro_balanced_accuracy"],
            (0.75 + (5.0 / 6.0)) / 2.0,
            places=4,
        )

        text = format_detailed_metrics_report(
            {
                "model": "ECGMLP",
                "split": "test",
                "global": g,
                "per_class": detailed["per_class"],
            }
        )
        self.assertIn("PR-AUC", text)
        self.assertIn("Bal. Acc.", text)
        self.assertIn("BalAcc", text)
        self.assertIn("NORM", text)
        self.assertIn("AFIB", text)

    def test_bias_audit_detects_hospital_gap(self) -> None:
        """Valida que a auditoria de vício detecta queda de desempenho entre hospitais."""
        from models.evaluation import compute_bias_audit

        # 40 exames MIMIC (previsão perfeita) + 40 exames PTBXL (previsão invertida/ruim)
        yt_m = np.tile(np.array([[1, 0], [0, 1]], dtype=np.float32), (20, 1))
        yp_m = np.tile(np.array([[0.9, 0.1], [0.1, 0.9]], dtype=np.float32), (20, 1))

        yt_p = np.tile(np.array([[1, 0], [0, 1]], dtype=np.float32), (20, 1))
        yp_p = np.tile(np.array([[0.1, 0.9], [0.9, 0.1]], dtype=np.float32), (20, 1))

        y_true = np.vstack([yt_m, yt_p])
        y_prob = np.vstack([yp_m, yp_p])
        meta = [{"source": "MIMIC", "sex": "M", "age_group": "45–64 anos"}] * 40 + [
            {"source": "PTBXL", "sex": "F", "age_group": "65–79 anos"}
        ] * 40

        audit = compute_bias_audit(
            y_true=y_true,
            y_prob=y_prob,
            thresholds=0.5,
            metadata=meta,
            class_names=("NORM", "MI"),
            min_group_samples=10,
        )
        self.assertIn("MIMIC", audit["by_source"])
        self.assertIn("PTBXL", audit["by_source"])
        self.assertAlmostEqual(audit["by_source"]["MIMIC"]["superclass_roc_auc"], 1.0)
        self.assertAlmostEqual(audit["by_source"]["PTBXL"]["superclass_roc_auc"], 0.0)
        self.assertTrue(any(a["level"] == "danger" for a in audit["alerts"]))


class TestECGResNet1D(unittest.TestCase):
    """Suíte de validação da arquitetura ECGResNet1D."""

    def setUp(self) -> None:
        torch.manual_seed(42)

    def test_resnet_output_shape_and_variable_lengths(self) -> None:
        """Verifica saída (Batch, 30) para 5.000 amostras e comprimentos variáveis."""
        model = ECGResNet1D(
            in_channels=12, num_classes=30, base_channels=32, use_se=True
        )
        model.eval()

        for seq_len in (2500, 5000, 7500):
            dummy_input = torch.randn(2, 12, seq_len)
            with torch.no_grad():
                output = model(dummy_input)
            self.assertEqual(output.shape, (2, 30))
            self.assertTrue(torch.isfinite(output).all())

    def test_resnet_backward_pass_with_and_without_se(self) -> None:
        """Garante gradientes finitos e não nulos em todos os parâmetros da ResNet-1D."""
        for use_se in (True, False):
            model = ECGResNet1D(
                in_channels=12,
                num_classes=30,
                base_channels=16,
                layers=(1, 1, 1, 1),
                kernel_size=5,
                use_se=use_se,
            )
            model.train()

            criterion = nn.BCEWithLogitsLoss()
            optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)

            dummy_input = torch.randn(4, 12, 1000)
            dummy_targets = torch.randint(0, 2, (4, 30)).float()

            optimizer.zero_grad()
            logits = model(dummy_input)
            loss = criterion(logits, dummy_targets)
            self.assertTrue(torch.isfinite(loss))
            loss.backward()

            for name, param in model.named_parameters():
                if param.requires_grad:
                    self.assertIsNotNone(param.grad, f"Gradiente nulo em '{name}'")
                    assert param.grad is not None
                    self.assertTrue(
                        torch.isfinite(param.grad).all(),
                        f"Gradiente não finito em '{name}'",
                    )
            optimizer.step()

    def test_resnet_factory_and_validation_errors(self) -> None:
        """Valida factory `get_model('resnet')` e exceções de entradas inválidas."""
        model = get_model("resnet", in_channels=12, num_classes=30, base_channels=16)
        self.assertIsInstance(model, ECGResNet1D)
        model_alias = get_model(
            "RESNET1D", in_channels=12, num_classes=30, base_channels=16
        )
        self.assertIsInstance(model_alias, ECGResNet1D)

        with self.assertRaises(ValueError):
            model(torch.randn(2, 5000))
        with self.assertRaises(ValueError):
            model(torch.randn(2, 6, 5000))
        with self.assertRaises(ValueError):
            ECGResNet1D(layers=(2, 2))

    def test_run_resnet_tuning_smoke(self) -> None:
        """Smoke test rápido de 2 trials do Optuna para ECGResNet1D."""
        inputs = torch.randn(4, 12, 250)
        targets = torch.randint(0, 2, (4, NUM_CLASSES)).float()
        loader = DataLoader(TensorDataset(inputs, targets), batch_size=2)

        study = run_resnet_tuning(
            train_loader=loader,
            val_loader=loader,
            n_trials=2,
            epochs_per_trial=1,
            device=torch.device("cpu"),
            show_progress=False,
        )
        self.assertEqual(len(study.trials), 2)
        self.assertIn("base_channels", study.best_params)
        self.assertIn("kernel_size", study.best_params)
        self.assertIn("use_se", study.best_params)
        self.assertIn("lr", study.best_params)


class TestECGMamba1D(unittest.TestCase):
    """Suíte de validação da arquitetura ECGMamba1D (BiMamba-2 SSD puro PyTorch)."""

    def setUp(self) -> None:
        torch.manual_seed(42)

    def test_ssd_chunked_matches_sequential_recurrence(self) -> None:
        """Valida equivalência matemática exata entre SSD por blocos e recorrência sequencial."""
        import torch.nn.functional as F

        from models.mamba import ssd_chunked_scan

        b, seq_len, heads, head_dim, d_state = 2, 70, 4, 8, 8
        x = torch.randn(b, seq_len, heads, head_dim)
        a_decay = -F.softplus(torch.randn(b, seq_len, heads) - 1.0)
        b_proj = torch.randn(b, seq_len, d_state)
        c_proj = torch.randn(b, seq_len, d_state)
        d_skip = torch.ones(heads)

        y_ssd = ssd_chunked_scan(x, a_decay, b_proj, c_proj, d_skip, chunk_size=32)

        state = torch.zeros(b, heads, head_dim, d_state)
        ys: list[torch.Tensor] = []
        for t in range(seq_len):
            a_t = torch.exp(a_decay[:, t]).unsqueeze(-1).unsqueeze(-1)
            state = a_t * state + torch.einsum("bhp,bn->bhpn", x[:, t], b_proj[:, t])
            y_t = torch.einsum("bhpn,bn->bhp", state, c_proj[:, t]) + x[
                :, t
            ] * d_skip.view(1, heads, 1)
            ys.append(y_t)
        y_ref = torch.stack(ys, dim=1)

        max_diff = float((y_ssd - y_ref).abs().max().item())
        self.assertLess(max_diff, 1e-4)

    def test_mamba_output_shape_and_variable_lengths(self) -> None:
        """Verifica saída (Batch, 30) para 5.000 amostras e comprimentos variáveis."""
        model = ECGMamba1D(
            in_channels=12,
            num_classes=30,
            d_model=64,
            n_layers=2,
            d_state=8,
            n_heads=4,
        )
        model.eval()

        for seq_len in (2500, 5000, 7500):
            dummy_input = torch.randn(2, 12, seq_len)
            with torch.no_grad():
                output = model(dummy_input)
            self.assertEqual(output.shape, (2, 30))
            self.assertTrue(torch.isfinite(output).all())

    def test_mamba_backward_pass(self) -> None:
        """Garante gradientes finitos e não nulos em todos os parâmetros do ECGMamba1D."""
        model = ECGMamba1D(
            in_channels=12,
            num_classes=30,
            d_model=64,
            n_layers=2,
            d_state=8,
            n_heads=4,
            chunk_size=32,
        )
        model.train()

        criterion = nn.BCEWithLogitsLoss()
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)

        dummy_input = torch.randn(2, 12, 1000)
        dummy_targets = torch.randint(0, 2, (2, 30)).float()

        optimizer.zero_grad()
        logits = model(dummy_input)
        loss = criterion(logits, dummy_targets)
        self.assertTrue(torch.isfinite(loss))
        loss.backward()

        for name, param in model.named_parameters():
            if param.requires_grad:
                self.assertIsNotNone(param.grad, f"Gradiente nulo em '{name}'")
                assert param.grad is not None
                self.assertTrue(
                    torch.isfinite(param.grad).all(),
                    f"Gradiente não finito em '{name}'",
                )
        optimizer.step()

    def test_mamba_factory_and_validation_errors(self) -> None:
        """Valida factory `get_model('mamba')` e exceções de entradas inválidas."""
        model = get_model(
            "mamba", in_channels=12, num_classes=30, d_model=64, n_layers=2, n_heads=4
        )
        self.assertIsInstance(model, ECGMamba1D)
        model_alias = get_model(
            "MAMBA1D",
            in_channels=12,
            num_classes=30,
            d_model=64,
            n_layers=2,
            n_heads=4,
        )
        self.assertIsInstance(model_alias, ECGMamba1D)

        with self.assertRaises(ValueError):
            model(torch.randn(2, 5000))
        with self.assertRaises(ValueError):
            model(torch.randn(2, 6, 5000))
        with self.assertRaises(ValueError):
            ECGMamba1D(n_layers=0)

    def test_run_mamba_tuning_smoke(self) -> None:
        """Smoke test rápido de 2 trials do Optuna para ECGMamba1D."""
        inputs = torch.randn(4, 12, 256)
        targets = torch.randint(0, 2, (4, NUM_CLASSES)).float()
        loader = DataLoader(TensorDataset(inputs, targets), batch_size=2)

        study = run_mamba_tuning(
            train_loader=loader,
            val_loader=loader,
            n_trials=2,
            epochs_per_trial=1,
            device=torch.device("cpu"),
            show_progress=False,
        )
        self.assertEqual(len(study.trials), 2)
        self.assertIn("d_model", study.best_params)
        self.assertIn("n_layers", study.best_params)
        self.assertIn("d_state", study.best_params)
        self.assertIn("lr", study.best_params)

    def test_mamba_stability_high_amplitude_and_nan_auc_guard(self) -> None:
        """Garante estabilidade numérica com sinais extremos (±10 mV) e proteção de AUC contra NaN."""
        model = ECGMamba1D(
            in_channels=12,
            num_classes=30,
            d_model=64,
            n_layers=2,
            d_state=8,
            n_heads=4,
            chunk_size=32,
        )
        model.train()

        criterion = nn.BCEWithLogitsLoss()
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)

        extreme_input = torch.randn(2, 12, 1000) * 10.0
        targets = torch.randint(0, 2, (2, 30)).float()

        optimizer.zero_grad()
        logits = model(extreme_input)
        self.assertTrue(torch.isfinite(logits).all())
        loss = criterion(logits, targets)
        self.assertTrue(torch.isfinite(loss))
        loss.backward()
        grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        self.assertTrue(torch.isfinite(grad_norm))
        optimizer.step()

        y_true = np.array([[1.0, 0.0], [0.0, 1.0]], dtype=np.float32)
        y_nan = np.array([[float("nan"), 0.5], [0.2, 0.8]], dtype=np.float32)
        self.assertEqual(compute_multilabel_macro_auc(y_true, y_nan), 0.0)


class TestECGHybridResNetMambaMLP(unittest.TestCase):
    """Suíte de validação da arquitetura híbrida ECGHybridResNetMambaMLP."""

    def setUp(self) -> None:
        torch.manual_seed(42)

    def test_hybrid_output_shape_and_variable_lengths(self) -> None:
        """Verifica saída (Batch, 30) para batch_size 1/2 e comprimentos variáveis."""
        model = ECGHybridResNetMambaMLP(
            in_channels=12,
            num_classes=30,
            base_channels=16,
            resnet_layers=(1, 1, 1),
            kernel_size=5,
            d_model=64,
            n_mamba_layers=2,
            d_state=8,
            n_heads=4,
            chunk_size=32,
            mlp_hidden_dims=(64, 32),
            use_resnet_skip=True,
            dropout=0.2,
        )
        model.eval()
        self.assertIsInstance(model.bridge, nn.Identity)

        for batch_size in (1, 2):
            for seq_len in (2500, 5000, 7500):
                dummy_input = torch.randn(batch_size, 12, seq_len)
                with torch.no_grad():
                    output = model(dummy_input)
                self.assertEqual(output.shape, (batch_size, 30))
                self.assertTrue(torch.isfinite(output).all())

    def test_hybrid_backward_pass_with_and_without_skip_and_bridge(self) -> None:
        """Garante gradientes finitos e não nulos com/sem skip e com bridge Linear/Identity."""
        configs = [
            (True, 32, nn.Identity),
            (False, 32, nn.Identity),
            (True, 64, nn.Linear),
            (False, 64, nn.Linear),
        ]
        for use_skip, d_model, expected_bridge in configs:
            model = ECGHybridResNetMambaMLP(
                in_channels=12,
                num_classes=30,
                base_channels=16,
                resnet_layers=(1, 1),
                kernel_size=5,
                d_model=d_model,
                n_mamba_layers=1,
                d_state=8,
                n_heads=4,
                chunk_size=32,
                mlp_hidden_dims=(64, 32),
                use_resnet_skip=use_skip,
                dropout=0.2,
            )
            self.assertIsInstance(model.bridge, expected_bridge)
            model.train()

            criterion = nn.BCEWithLogitsLoss()
            optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)

            dummy_input = torch.randn(2, 12, 512)
            dummy_targets = torch.randint(0, 2, (2, 30)).float()

            optimizer.zero_grad()
            logits = model(dummy_input)
            loss = criterion(logits, dummy_targets)
            self.assertTrue(torch.isfinite(loss))
            loss.backward()

            for name, param in model.named_parameters():
                if param.requires_grad:
                    self.assertIsNotNone(param.grad, f"Gradiente nulo em '{name}'")
                    assert param.grad is not None
                    self.assertTrue(
                        torch.isfinite(param.grad).all(),
                        f"Gradiente não finito em '{name}'",
                    )
            optimizer.step()

    def test_hybrid_factory_and_validation_errors(self) -> None:
        """Valida factory `get_model('hybrid')`, aliases e exceções de entrada inválida."""
        for alias in ("hybrid", "HYBRID1D", "resnet_mamba_mlp"):
            model = get_model(
                alias,
                in_channels=12,
                num_classes=30,
                base_channels=16,
                resnet_layers=(1, 1),
                d_model=32,
                n_mamba_layers=1,
                n_heads=4,
            )
            self.assertIsInstance(model, ECGHybridResNetMambaMLP)

        model = ECGHybridResNetMambaMLP(
            base_channels=16,
            resnet_layers=(1, 1),
            d_model=32,
            n_mamba_layers=1,
            n_heads=4,
        )
        with self.assertRaises(ValueError):
            model(torch.randn(2, 5000))
        with self.assertRaises(ValueError):
            model(torch.randn(2, 6, 5000))
        with self.assertRaises(ValueError):
            ECGHybridResNetMambaMLP(resnet_layers=())
        with self.assertRaises(ValueError):
            ECGHybridResNetMambaMLP(resnet_layers=(2, 0))
        with self.assertRaises(ValueError):
            ECGHybridResNetMambaMLP(n_mamba_layers=0)

    def test_hybrid_checkpoint_roundtrip(self) -> None:
        """Garante reconstrução fiel via `load_model_from_checkpoint`."""
        cfg = {
            "in_channels": 12,
            "num_classes": 30,
            "base_channels": 16,
            "resnet_layers": (1, 2),
            "kernel_size": 5,
            "use_se": True,
            "d_model": 48,
            "n_mamba_layers": 2,
            "d_state": 8,
            "expand": 2,
            "n_heads": 4,
            "conv_kernel": 4,
            "chunk_size": 32,
            "mlp_hidden_dims": (64, 32),
            "use_resnet_skip": True,
            "dropout": 0.25,
        }
        model = ECGHybridResNetMambaMLP(**cfg)
        model.eval()
        x = torch.randn(2, 12, 512)
        with torch.no_grad():
            expected = model(x)

        ckpt = {
            "model_name": "ECGHybridResNetMambaMLP",
            "config": cfg,
            "state_dict": model.state_dict(),
        }
        reloaded = load_model_from_checkpoint(ckpt, device=torch.device("cpu"))
        self.assertIsInstance(reloaded, ECGHybridResNetMambaMLP)
        with torch.no_grad():
            actual = reloaded(x)
        self.assertTrue(torch.allclose(expected, actual, atol=1e-6))

    def test_hybrid_stability_high_amplitude(self) -> None:
        """Garante estabilidade numérica com sinais extremos (±10 mV)."""
        model = ECGHybridResNetMambaMLP(
            base_channels=16,
            resnet_layers=(1, 1),
            d_model=32,
            n_mamba_layers=1,
            d_state=8,
            n_heads=4,
            chunk_size=32,
            mlp_hidden_dims=(64, 32),
        )
        model.train()
        criterion = nn.BCEWithLogitsLoss()
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)

        extreme_input = torch.randn(2, 12, 512) * 10.0
        targets = torch.randint(0, 2, (2, NUM_CLASSES)).float()

        optimizer.zero_grad()
        logits = model(extreme_input)
        self.assertTrue(torch.isfinite(logits).all())
        loss = criterion(logits, targets)
        self.assertTrue(torch.isfinite(loss))
        loss.backward()
        grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        self.assertTrue(torch.isfinite(grad_norm))
        optimizer.step()

    def test_run_hybrid_tuning_smoke(self) -> None:
        """Smoke test rápido de 2 trials do Optuna para ECGHybridResNetMambaMLP."""
        inputs = torch.randn(4, 12, 256)
        targets = torch.randint(0, 2, (4, NUM_CLASSES)).float()
        loader = DataLoader(TensorDataset(inputs, targets), batch_size=2)

        study = run_hybrid_tuning(
            train_loader=loader,
            val_loader=loader,
            n_trials=2,
            epochs_per_trial=1,
            device=torch.device("cpu"),
            show_progress=False,
        )
        self.assertEqual(len(study.trials), 2)
        for key in (
            "base_channels",
            "kernel_size",
            "d_model",
            "n_mamba_layers",
            "d_state",
            "mlp_hidden_dims",
            "use_resnet_skip",
            "dropout",
            "lr",
        ):
            self.assertIn(key, study.best_params)


if __name__ == "__main__":
    unittest.main()
