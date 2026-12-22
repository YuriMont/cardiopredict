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

        # 1. Shift não-circular: rampa monótona deve permanecer não-decrescente (sem costura)
        ramp = (
            torch.linspace(0.0, 1.0, 5000).view(1, 1, 5000).expand(8, 12, 5000).clone()
        )
        aug_shift = ECGPhysiologicalAugment(
            max_shift_ratio=0.10,
            amplitude_scale_jitter=0.0,
            noise_std=0.0,
            lead_dropout_prob=0.0,
        )
        aug_shift.train()
        shifted = aug_shift(ramp)
        self.assertTrue(bool(torch.all(shifted[:, :, 1:] >= shifted[:, :, :-1]).item()))

        # 2. Escala global preserva razões inter-derivação e respeita [0.9, 1.1]
        leads_const = torch.ones(16, 12, 100)
        leads_const[:, 1, :] = 2.0
        aug_scale = ECGPhysiologicalAugment(
            max_shift_ratio=0.0,
            amplitude_scale_jitter=0.10,
            noise_std=0.0,
            lead_dropout_prob=0.0,
        )
        aug_scale.train()
        scaled = aug_scale(leads_const)
        self.assertTrue(
            torch.allclose(
                scaled[:, 1, :] / scaled[:, 0, :], torch.full((16, 100), 2.0)
            )
        )
        self.assertGreaterEqual(float(scaled[:, 0, 0].min().item()), 0.90 - 1e-6)
        self.assertLessEqual(float(scaled[:, 0, 0].max().item()), 1.10 + 1e-6)

        # 3. Ruído limitado em banda (<= 75 Hz) com RMS exato ≈ 0.015 mV
        torch.manual_seed(0)
        aug_noise = ECGPhysiologicalAugment(
            max_shift_ratio=0.0,
            amplitude_scale_jitter=0.0,
            noise_std=0.015,
            lead_dropout_prob=0.0,
        )
        aug_noise.train()
        noise = aug_noise(torch.zeros(16, 12, 5000))
        self.assertAlmostEqual(float(noise.std().item()), 0.015, delta=1.5e-3)
        freqs = torch.fft.rfftfreq(5000, d=1.0 / 500.0)
        psd = torch.fft.rfft(noise, dim=-1).abs().pow(2).mean(dim=(0, 1))
        in_band_ratio = float((psd[freqs <= 100.0].sum() / psd.sum()).item())
        high_band_ratio = float((psd[freqs >= 125.0].sum() / psd.sum()).item())
        self.assertGreater(in_band_ratio, 0.98)
        self.assertLess(high_band_ratio, 0.005)

        # 4. Lead dropout branchless: exatamente 1 derivação zerada por exame (sem mutar entrada)
        ones_in = torch.ones(8, 12, 64)
        aug_drop = ECGPhysiologicalAugment(
            max_shift_ratio=0.0,
            amplitude_scale_jitter=0.0,
            noise_std=0.0,
            lead_dropout_prob=1.0,
        )
        aug_drop.train()
        dropped = aug_drop(ones_in)
        zeroed_leads_per_sample = (dropped.abs().sum(dim=-1) == 0.0).sum(dim=-1)
        self.assertTrue(
            torch.equal(zeroed_leads_per_sample, torch.ones(8, dtype=torch.long))
        )
        self.assertTrue(torch.equal(ones_in, torch.ones(8, 12, 64)))

        # 5. Buffer FIR não sofre downcast permanente sob entrada bfloat16 (AMP-safe)
        _ = aug_noise(torch.zeros(2, 12, 128, dtype=torch.bfloat16))
        self.assertIsNotNone(aug_noise._noise_kernel)
        assert aug_noise._noise_kernel is not None
        self.assertEqual(aug_noise._noise_kernel.dtype, torch.float32)

        # 6. Validação de argumentos inválidos (incluindo NaN e noise_lowpass_hz <= 0)
        with self.assertRaises(ValueError):
            ECGPhysiologicalAugment(max_shift_ratio=1.0)
        with self.assertRaises(ValueError):
            ECGPhysiologicalAugment(noise_std=-0.01)
        with self.assertRaises(ValueError):
            ECGPhysiologicalAugment(noise_std=float("nan"))
        with self.assertRaises(ValueError):
            ECGPhysiologicalAugment(noise_lowpass_hz=0.0)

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


class TestTuningOptimizations(unittest.TestCase):
    """Testes das otimizações do módulo src/models/tuning.py."""

    def test_macro_auc_min_weight_u_ignore(self) -> None:
        """Garante que min_weight=1.0 ignora entradas incertas (0.5) e mascaradas (0.0)."""
        y_true = np.array([[1.0], [0.0], [1.0], [0.0]], dtype=np.float32)
        # Amostras certas (idx 0, 1) são perfeitas; incertas (idx 2, 3) estão invertidas
        y_scores = np.array([[0.9], [0.1], [0.05], [0.95]], dtype=np.float32)
        weights = np.array([[1.0], [1.0], [0.5], [0.5]], dtype=np.float32)

        auc_all = compute_multilabel_macro_auc(
            y_true, y_scores, sample_weights=weights, min_weight=0.0
        )
        auc_certain = compute_multilabel_macro_auc(
            y_true, y_scores, sample_weights=weights, min_weight=1.0
        )
        self.assertLess(auc_all, 0.75)
        self.assertAlmostEqual(auc_certain, 1.0, places=5)

    def test_baseline_enqueue_and_sqlite_resume(self) -> None:
        """Verifica enfileiramento do baseline no Trial 0, TPE calibrado e retomada SQLite."""
        import tempfile
        from pathlib import Path

        from models.tuning import DEFAULT_TRIAL_PARAMS, _resolve_startup_trials

        self.assertEqual(_resolve_startup_trials(8), 3)
        self.assertEqual(_resolve_startup_trials(10), 3)
        self.assertEqual(_resolve_startup_trials(15), 5)

        inputs = torch.randn(6, 12, 250)
        targets = torch.randint(0, 2, (6, NUM_CLASSES)).float()
        loader = DataLoader(TensorDataset(inputs, targets), batch_size=3)

        with tempfile.TemporaryDirectory() as tmp_dir:
            storage_url = f"sqlite:///{Path(tmp_dir) / 'optuna_test.db'}"
            study_1 = run_mlp_tuning(
                train_loader=loader,
                val_loader=loader,
                n_trials=1,
                epochs_per_trial=2,
                device=torch.device("cpu"),
                show_progress=False,
                storage=storage_url,
                load_if_exists=True,
                enqueue_default=True,
            )
            self.assertEqual(len(study_1.trials), 1)
            self.assertEqual(study_1.trials[0].params, DEFAULT_TRIAL_PARAMS["mlp"])

            study_2 = run_mlp_tuning(
                train_loader=loader,
                val_loader=loader,
                n_trials=1,
                epochs_per_trial=2,
                device=torch.device("cpu"),
                show_progress=False,
                storage=storage_url,
                load_if_exists=True,
                enqueue_default=True,
            )
            self.assertEqual(len(study_2.trials), 2)

    def test_oom_error_is_pruned_gracefully(self) -> None:
        """Garante que torch.cuda.OutOfMemoryError poda o trial em vez de abortar o estudo."""
        import optuna

        from models.tuning import _run_trial_loop

        class _OOMModel(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.weight = torch.nn.Parameter(torch.ones(1))

            def forward(self, x: torch.Tensor) -> torch.Tensor:
                raise torch.cuda.OutOfMemoryError("Simulated CUDA OOM")

        inputs = torch.randn(4, 12, 100)
        targets = torch.randint(0, 2, (4, NUM_CLASSES)).float()
        loader = DataLoader(TensorDataset(inputs, targets), batch_size=2)

        study = optuna.create_study(direction="maximize")
        study.optimize(
            lambda trial: _run_trial_loop(
                trial=trial,
                model_builder=_OOMModel,
                learning_rate=1e-3,
                params_summary="oom_test",
                train_loader=loader,
                val_loader=loader,
                device=torch.device("cpu"),
                epochs=1,
                show_progress=False,
            ),
            n_trials=1,
        )
        self.assertEqual(len(study.trials), 1)
        self.assertEqual(study.trials[0].state, optuna.trial.TrialState.PRUNED)


class TestEvaluationAndTrainOptimizations(unittest.TestCase):
    """Testes das correções e otimizações em models/evaluation/ e models/train/."""

    def test_weighted_ece_follows_bin_support(self) -> None:
        """Garante que o ECE pondera cada bin por n_b / N (Guo et al., 2017)."""
        from models.evaluation import compute_weighted_ece

        # 98 amostras perfeitamente calibradas no bin 0 (y=0, p=0.0) + 2 amostras no último bin (y=0, p=1.0)
        # ECE ponderado real = (98/100)*0.0 + (2/100)*1.0 = 0.02 (não 0.50 de média simples!)
        y_true = np.zeros(100, dtype=np.int32)
        y_prob = np.array([0.0] * 98 + [1.0] * 2, dtype=np.float32)

        ece = compute_weighted_ece(y_true, y_prob, n_bins=15)
        self.assertAlmostEqual(ece, 0.02, places=6)

    def test_vectorized_metrics_match_sklearn_with_masks(self) -> None:
        """Confirma paridade numérica exata das métricas vetorizadas com o scikit-learn."""
        from typing import Any

        from sklearn import metrics as _sk_metrics

        from models.evaluation import compute_detailed_multilabel_metrics
        from models.train import compute_multilabel_f1_scores

        sk_metrics: Any = _sk_metrics

        rng = np.random.default_rng(123)
        y_true = rng.integers(0, 2, size=(60, 5)).astype(np.float32)
        y_prob = rng.uniform(0.0, 1.0, size=(60, 5)).astype(np.float32)
        weights = rng.choice(
            [0.0, 0.5, 1.0], size=(60, 5), p=[0.15, 0.25, 0.60]
        ).astype(np.float32)
        thresholds = np.array([0.3, 0.5, 0.6, 0.4, 0.7], dtype=np.float32)

        detailed = compute_detailed_multilabel_metrics(
            y_true=y_true,
            y_prob=y_prob,
            thresholds=thresholds,
            class_names=("NORM", "MI", "STTC", "CD", "HYP"),
            sample_weights=weights,
        )
        f1_dict = compute_multilabel_f1_scores(
            y_true, y_prob, threshold=thresholds, sample_weights=weights
        )

        valid_mask = weights > 0.0
        y_true_int = (y_true >= 0.5).astype(np.int32)
        y_pred = (y_prob >= thresholds[None, :]).astype(np.int32)

        for i, row in enumerate(detailed["per_class"]):
            cv = valid_mask[:, i]
            yt_i, ypr_i = y_true_int[cv, i], y_pred[cv, i]
            self.assertAlmostEqual(
                row["f1"],
                float(sk_metrics.f1_score(yt_i, ypr_i, zero_division=0)),
                places=6,
            )
            self.assertAlmostEqual(
                row["recall"],
                float(sk_metrics.recall_score(yt_i, ypr_i, zero_division=0)),
                places=6,
            )
            self.assertAlmostEqual(
                row["precision"],
                float(sk_metrics.precision_score(yt_i, ypr_i, zero_division=0)),
                places=6,
            )
            self.assertAlmostEqual(
                row["specificity"],
                float(sk_metrics.recall_score(1 - yt_i, 1 - ypr_i, zero_division=0)),
                places=6,
            )

        self.assertAlmostEqual(
            f1_dict["macro_f1"], detailed["global"]["macro_f1"], places=6
        )
        self.assertAlmostEqual(
            f1_dict["micro_f1"], detailed["global"]["micro_f1"], places=6
        )

    def test_calibrate_thresholds_min_weight_u_ignore(self) -> None:
        """Verifica que calibrate_optimal_thresholds(min_weight=1.0) ignora rótulos incertos."""
        from models.train import calibrate_optimal_thresholds

        y_true = np.array([[0], [0], [1], [1], [1], [1]], dtype=np.float32)
        # Certos (w=1.0): negativos em 0.1/0.2, positivos em 0.8/0.9 -> limiar ótimo ~0.8
        # Incertos (w=0.5): positivos com prob baixa 0.25/0.30 (puxariam limiar para baixo se incluídos)
        y_prob = np.array(
            [[0.1], [0.2], [0.8], [0.9], [0.25], [0.30]], dtype=np.float32
        )
        weights = np.array([[1.0], [1.0], [1.0], [1.0], [0.5], [0.5]], dtype=np.float32)

        th_certain = calibrate_optimal_thresholds(
            y_true, y_prob, sample_weights=weights, min_weight=1.0
        )
        self.assertGreaterEqual(float(th_certain[0]), 0.75)

    def test_atomic_save_checkpoint_and_metrics_json(self) -> None:
        """Verifica escrita atômica de checkpoint .pt e relatório .json sem resíduos .tmp."""
        import tempfile
        from pathlib import Path

        from models.evaluation import load_metrics_report, save_metrics_report
        from models.train import _atomic_torch_save

        with tempfile.TemporaryDirectory() as tmp_dir:
            base = Path(tmp_dir)
            ckpt_path = base / "model_best.pt"
            json_path = base / "model_best_metrics.json"

            _atomic_torch_save({"val": 42}, ckpt_path)
            save_metrics_report({"macro_roc_auc": 0.95}, json_path)

            self.assertTrue(ckpt_path.exists())
            self.assertTrue(json_path.exists())
            self.assertFalse(ckpt_path.with_suffix(".pt.tmp").exists())
            self.assertFalse(json_path.with_suffix(".json.tmp").exists())
            self.assertEqual(load_metrics_report(json_path)["macro_roc_auc"], 0.95)

    def test_optimizer_param_groups_exclude_norm_bias_and_ssm_1d(self) -> None:
        """Verifica que AdamW não aplica weight_decay em bias, Norm e a_log/d_skip do SSM."""
        from models.train import _build_optimizer_param_groups

        model = ECGMamba1D(
            in_channels=12, num_classes=NUM_CLASSES, d_model=32, n_layers=1
        )
        groups = _build_optimizer_param_groups(model, weight_decay=1e-4)
        self.assertEqual(len(groups), 2)

        decay_ids = {id(p) for p in groups[0]["params"]}
        no_decay_ids = {id(p) for p in groups[1]["params"]}
        self.assertEqual(groups[0]["weight_decay"], 1e-4)
        self.assertEqual(groups[1]["weight_decay"], 0.0)
        self.assertTrue(decay_ids.isdisjoint(no_decay_ids))

        all_trainable = [p for p in model.parameters() if p.requires_grad]
        self.assertEqual(len(decay_ids) + len(no_decay_ids), len(all_trainable))

        for name, param in model.named_parameters():
            if any(k in name.lower() for k in ("bias", "norm", "a_log", "d_skip")):
                self.assertIn(id(param), no_decay_ids)


if __name__ == "__main__":
    unittest.main()
