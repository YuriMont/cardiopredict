"""Motor de Atribuições XAI para ECG de 12 Derivações (PyTorch Puro).

Implementa três paradigmas complementares da literatura de explicabilidade sobre
os 4 modelos multilabel (`ECGMLP`, `ECGResNet1D`, `ECGMamba1D` e
`ECGHybridResNetMambaMLP`):
  1. `gradcam` (**Grad-CAM 1D** — Selvaraju et al., 2017, *ICCV*, pp. 618–626):
     localização temporal compartilhada `(L,)` sobre `ECGResNet1D.stage4`,
     `ECGMamba1D.final_norm` e `ECGHybridResNetMambaMLP.final_norm`. Adota
     Grad-CAM puro com `ReLU` (e nunca Guided Backprop / Guided Grad-CAM), pois
     passa nas checagens de sanidade de aleatorização de parâmetros (Adebayo et
     al., 2018, *NeurIPS*). Rejeita `ECGMLP` por ausência de mapa temporal após
     o *flatten*.
  2. `integrated_gradients` (**Integrated Gradients** — Sundararajan, Taly & Yan,
     2017, *ICML / PMLR 70*, pp. 3319–3328): atribuição axiomática completa
     `(12, L)` nos 4 modelos, satisfazendo Sensibilidade e Invariância de
     Implementação. Utiliza a **linha isoelétrica `0,0 mV`** (ausência de
     potencial elétrico cardíaco) como baseline físico, quadratura trapezoidal
     composta (erro O(1/N^2)) e auditoria explícita do **axioma de completude**
     (`convergence_delta = |(f(x) - f(0)) - sum(IG)|`).
  3. `lead_occlusion` (**Oclusão Contrafactual por Derivação** — Zeiler & Fergus,
     2014, *ECCV*, pp. 825–827): perturbação agnóstica a modelo em lote único
     `(13, 12, L)`, substituindo cada derivação pela linha isoelétrica `0,0 mV`
     e medindo a queda direta de probabilidade (`Δp`) e logit (`Δz`).
"""

from __future__ import annotations

import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

# Garante resolução dos módulos internos dentro de `src/`
SRC_DIR = Path(__file__).resolve().parent.parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from core.constants import (
    CHECKPOINTS_DIR,
    MODEL_CHECKPOINT_FILENAMES,
    STANDARD_LEADS,
    TARGET_CLASSES,
)
from models.evaluation import load_model_from_checkpoint
from models.hybrid import ECGHybridResNetMambaMLP
from models.mamba import ECGMamba1D
from models.mlp import ECGMLP
from models.resnet import ECGResNet1D

VALID_XAI_METHODS: tuple[str, ...] = (
    "gradcam",
    "integrated_gradients",
    "lead_occlusion",
)

_MODEL_ALIAS_MAP: dict[str, str] = {
    "mlp": "mlp",
    "ecgmlp": "mlp",
    "resnet": "resnet",
    "resnet1d": "resnet",
    "ecgresnet1d": "resnet",
    "mamba": "mamba",
    "mamba1d": "mamba",
    "ecgmamba1d": "mamba",
    "hybrid": "hybrid",
    "hybrid1d": "hybrid",
    "ecghybrid": "hybrid",
    "ecghybridresnetmamba": "hybrid",
    "ecghybridresnetmambamlp": "hybrid",
    "resnet_mamba_mlp": "hybrid",
}


def canonical_model_key(model_name: str) -> str:
    """Normaliza apelidos de modelo para a chave canônica ('mlp', 'resnet', 'mamba', 'hybrid')."""
    normalized = model_name.lower().strip()
    if normalized in _MODEL_ALIAS_MAP:
        return _MODEL_ALIAS_MAP[normalized]
    raise ValueError(
        f"Modelo '{model_name}' não reconhecido. Use um de: ['mlp', 'resnet', 'mamba', 'hybrid']."
    )


def resolve_checkpoint_path(model_or_path: str | Path) -> Path:
    """Resolve um apelido de modelo ou caminho direto para o arquivo `.pt` do checkpoint."""
    candidate = Path(model_or_path)
    if candidate.exists() and candidate.is_file():
        return candidate

    normalized = str(model_or_path).lower().strip()
    if normalized in _MODEL_ALIAS_MAP:
        key = _MODEL_ALIAS_MAP[normalized]
        return CHECKPOINTS_DIR / MODEL_CHECKPOINT_FILENAMES[key]

    return candidate


def resolve_class_index(
    class_target: int | str,
    class_names: tuple[str, ...] = TARGET_CLASSES,
) -> tuple[int, str]:
    """Converte índice inteiro ou nome de classe (case-insensitive) em `(idx, nome)`."""
    if isinstance(class_target, int):
        if class_target < 0 or class_target >= len(class_names):
            raise ValueError(
                f"Índice de classe fora dos limites: {class_target} (total: {len(class_names)})."
            )
        return class_target, class_names[class_target]

    target_upper = class_target.strip().upper()
    for idx, name in enumerate(class_names):
        if name.upper() == target_upper:
            return idx, name

    raise ValueError(
        f"Classe '{class_target}' não encontrada em TARGET_CLASSES. "
        f"Exemplos válidos: {', '.join(class_names[:8])}."
    )


def apply_signal_standardization(
    signal: torch.Tensor,
    standardize_mode: str = "none",
) -> torch.Tensor:
    """Aplica a mesma normalização do `CardioECGDataset` a um tensor `(12, L)` ou `(B, 12, L)`."""
    mode = standardize_mode.lower().strip()
    if mode == "none":
        return signal
    if mode == "per_lead":
        mean = signal.mean(dim=-1, keepdim=True)
        std = signal.std(dim=-1, keepdim=True).clamp_min(1e-6)
        return (signal - mean) / std
    if mode == "global":
        reduce_dims = (-2, -1) if signal.dim() == 3 else (0, 1)
        mean = signal.mean(dim=reduce_dims, keepdim=True)
        std = signal.std(dim=reduce_dims, keepdim=True).clamp_min(1e-6)
        return (signal - mean) / std
    raise ValueError(
        f"Modo de padronização '{standardize_mode}' inválido. Use 'none', 'per_lead' ou 'global'."
    )


def _normalize_01(values: np.ndarray) -> np.ndarray:
    """Normaliza um vetor 1D/ND com segurança para a faixa `[0.0, 1.0]`."""
    arr = np.asarray(values, dtype=np.float32)
    min_val = float(arr.min())
    max_val = float(arr.max())
    span = max_val - min_val
    if span <= 1e-12:
        return np.zeros_like(arr, dtype=np.float32)
    return ((arr - min_val) / span).astype(np.float32)


def _normalize_distribution(values: np.ndarray) -> np.ndarray:
    """Normaliza pesos não-negativos para somar 1.0 (ou vetor nulo se tudo for zero)."""
    arr = np.asarray(values, dtype=np.float32)
    total = float(arr.sum())
    if total <= 1e-12:
        return np.zeros_like(arr, dtype=np.float32)
    return (arr / total).astype(np.float32)


def smooth_1d(values: np.ndarray, window_size: int = 25) -> np.ndarray:
    """Suavização leve por média móvel (apenas para exibição visual de mapas de calor)."""
    arr = np.asarray(values, dtype=np.float32)
    if window_size <= 1 or arr.size < window_size:
        return arr.copy()
    kernel = np.ones(window_size, dtype=np.float32) / float(window_size)
    smoothed = np.convolve(arr, kernel, mode="same")
    return _normalize_01(smoothed)


def _prepare_single_signal(signal: torch.Tensor | np.ndarray) -> torch.Tensor:
    """Normaliza entrada para tensor PyTorch float32 de shape `(1, 12, L)`."""
    tensor = (
        signal.detach().clone().float()
        if isinstance(signal, torch.Tensor)
        else torch.as_tensor(signal, dtype=torch.float32)
    )
    if tensor.dim() == 2:
        # Aceita tanto (12, L) quanto (L, 12) caso venha direto do preprocessador WFDB
        if tensor.shape[0] != 12 and tensor.shape[1] == 12:
            tensor = tensor.transpose(0, 1).contiguous()
        tensor = tensor.unsqueeze(0)
    elif tensor.dim() == 3:
        if tensor.shape[0] != 1:
            raise ValueError(
                f"O explicador processa 1 exame por chamada, mas recebeu batch={tensor.shape[0]}."
            )
        if tensor.shape[1] != 12 and tensor.shape[2] == 12:
            tensor = tensor.transpose(1, 2).contiguous()
    else:
        raise ValueError(
            f"Sinal esperado com 2 ou 3 dimensões ((12, L) ou (1, 12, L)), recebeu shape {tuple(tensor.shape)}."
        )
    return tensor


@dataclass(slots=True)
class LoadedModelBundle:
    """Agrupa modelo carregado, limiares ótimos e metadados do checkpoint."""

    model: nn.Module
    model_name: str
    canonical_key: str
    checkpoint_path: Path | None
    config: dict[str, Any]
    optimal_thresholds: np.ndarray
    standardize_mode: str
    device: torch.device


@dataclass(slots=True)
class ExplanationResult:
    """Resultado padronizado de uma explicação XAI para um exame e uma patologia alvo."""

    model_name: str
    method: str
    class_idx: int
    class_name: str
    logit: float
    probability: float
    threshold: float
    predicted_positive: bool
    temporal_importance: np.ndarray | None = None
    attribution_map: np.ndarray | None = None
    lead_importance: np.ndarray | None = None
    lead_signed_scores: np.ndarray | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def top_leads(self, k: int = 3) -> list[dict[str, Any]]:
        """Retorna as top-k derivações mais importantes ordenadas por peso decrescente."""
        if self.lead_importance is None:
            return []
        order = np.argsort(self.lead_importance)[::-1][:k]
        results: list[dict[str, Any]] = []
        for rank_idx, lead_idx in enumerate(order, start=1):
            idx_int = int(lead_idx)
            lead_name = (
                STANDARD_LEADS[idx_int]
                if idx_int < len(STANDARD_LEADS)
                else f"Lead_{idx_int}"
            )
            entry: dict[str, Any] = {
                "rank": rank_idx,
                "lead": lead_name,
                "lead_idx": idx_int,
                "importance": float(self.lead_importance[idx_int]),
            }
            if self.lead_signed_scores is not None:
                entry["signed_score"] = float(self.lead_signed_scores[idx_int])
            results.append(entry)
        return results

    def to_dict(self, include_arrays: bool = False) -> dict[str, Any]:
        """Serializa a explicação para dicionário compatível com JSON."""
        data: dict[str, Any] = {
            "model_name": self.model_name,
            "method": self.method,
            "class_idx": self.class_idx,
            "class_name": self.class_name,
            "logit": self.logit,
            "probability": self.probability,
            "threshold": self.threshold,
            "predicted_positive": self.predicted_positive,
            "top_leads": self.top_leads(k=12),
            "metadata": self.metadata,
        }
        if include_arrays:
            data["temporal_importance"] = (
                self.temporal_importance.tolist()
                if self.temporal_importance is not None
                else None
            )
            data["lead_importance"] = (
                self.lead_importance.tolist()
                if self.lead_importance is not None
                else None
            )
            data["lead_signed_scores"] = (
                self.lead_signed_scores.tolist()
                if self.lead_signed_scores is not None
                else None
            )
        return data


def load_xai_model(
    model_or_path: str | Path,
    device: torch.device | None = None,
) -> LoadedModelBundle:
    """Carrega um checkpoint treinado e retorna o bundle pronto para inferência e XAI."""
    ckpt_path = resolve_checkpoint_path(model_or_path)
    if not ckpt_path.exists():
        raise FileNotFoundError(f"Checkpoint não encontrado: {ckpt_path}")

    resolved_device = (
        device
        if device is not None
        else torch.device("cuda" if torch.cuda.is_available() else "cpu")
    )
    ckpt: dict[str, Any] = torch.load(
        str(ckpt_path), map_location="cpu", weights_only=False
    )
    model = load_model_from_checkpoint(ckpt, resolved_device)
    model_name = str(ckpt.get("model_name", type(model).__name__))
    cfg = dict(ckpt.get("config", {}))
    num_classes = int(cfg.get("num_classes", len(TARGET_CLASSES)))
    thresholds = np.asarray(
        ckpt.get("optimal_thresholds", np.full(num_classes, 0.5, dtype=np.float32)),
        dtype=np.float32,
    )
    standardize_mode = str(cfg.get("standardize_mode", "none"))

    return LoadedModelBundle(
        model=model,
        model_name=model_name,
        canonical_key=canonical_model_key(model_name),
        checkpoint_path=ckpt_path,
        config=cfg,
        optimal_thresholds=thresholds,
        standardize_mode=standardize_mode,
        device=resolved_device,
    )


class ECGExplainer:
    """Interface unificada de XAI para modelos multilabel de ECG 12 Derivações."""

    def __init__(
        self,
        model: nn.Module,
        device: torch.device | None = None,
        model_name: str | None = None,
        optimal_thresholds: np.ndarray | None = None,
        standardize_mode: str = "none",
        class_names: tuple[str, ...] = TARGET_CLASSES,
    ) -> None:
        self.device = (
            device
            if device is not None
            else next(model.parameters()).device
            if any(True for _ in model.parameters())
            else torch.device("cpu")
        )
        self.model = model.to(self.device)
        self.model.eval()
        self.model_name = model_name or type(model).__name__
        self.class_names = class_names
        self.standardize_mode = standardize_mode
        self.optimal_thresholds = (
            np.asarray(optimal_thresholds, dtype=np.float32)
            if optimal_thresholds is not None
            else np.full(len(class_names), 0.5, dtype=np.float32)
        )

    @classmethod
    def from_checkpoint(
        cls,
        model_or_path: str | Path,
        device: torch.device | None = None,
    ) -> ECGExplainer:
        """Instancia o explicador diretamente a partir de um checkpoint salvo."""
        bundle = load_xai_model(model_or_path, device=device)
        return cls(
            model=bundle.model,
            device=bundle.device,
            model_name=bundle.model_name,
            optimal_thresholds=bundle.optimal_thresholds,
            standardize_mode=bundle.standardize_mode,
        )

    @property
    def supports_gradcam(self) -> bool:
        """Indica se a arquitetura possui camada temporal compatível com Grad-CAM 1D."""
        return isinstance(
            self.model, (ECGResNet1D, ECGMamba1D, ECGHybridResNetMambaMLP)
        )

    @property
    def supported_methods(self) -> tuple[str, ...]:
        """Lista os métodos de explicação suportados pela arquitetura atual."""
        if self.supports_gradcam:
            return ("gradcam", "integrated_gradients", "lead_occlusion")
        return ("integrated_gradients", "lead_occlusion")

    def _prepare_input(
        self,
        signal: torch.Tensor | np.ndarray,
        apply_standardize: bool = False,
    ) -> torch.Tensor:
        tensor = _prepare_single_signal(signal)
        if apply_standardize:
            tensor = apply_signal_standardization(tensor, self.standardize_mode)
        return tensor.to(self.device)

    def _threshold_for(self, class_idx: int) -> float:
        """Retorna o limiar calibrado da classe (ou fallback `0.5` se ausente)."""
        if class_idx < self.optimal_thresholds.size:
            return float(self.optimal_thresholds[class_idx])
        return 0.5

    def predict(
        self,
        signal: torch.Tensor | np.ndarray,
        apply_standardize: bool = False,
    ) -> dict[str, Any]:
        """Executa predição multilabel completa para um exame de ECG `(12, L)`."""
        x = self._prepare_input(signal, apply_standardize=apply_standardize)
        self.model.eval()
        with torch.no_grad():
            logits_t = self.model(x)[0].float().cpu()
            probs_t = torch.sigmoid(logits_t)

        logits = logits_t.numpy()
        probs = probs_t.numpy()
        if self.optimal_thresholds.size >= len(probs):
            thresholds = self.optimal_thresholds[: len(probs)]
        else:
            thresholds = np.full(len(probs), 0.5, dtype=np.float32)
            thresholds[: self.optimal_thresholds.size] = self.optimal_thresholds
        positives = probs >= thresholds

        predicted_classes: list[dict[str, Any]] = []
        for idx in np.argsort(probs)[::-1]:
            i = int(idx)
            cls_name = (
                self.class_names[i] if i < len(self.class_names) else f"class_{i}"
            )
            predicted_classes.append(
                {
                    "class_idx": i,
                    "class_name": cls_name,
                    "logit": float(logits[i]),
                    "probability": float(probs[i]),
                    "threshold": float(thresholds[i]),
                    "predicted_positive": bool(positives[i]),
                }
            )

        # Seleciona como alvo padrão a classe positiva com maior margem acima do limiar,
        # ou a maior probabilidade caso nenhuma ultrapasse o limiar.
        pos_indices = np.where(positives)[0]
        if pos_indices.size > 0:
            best_idx = int(pos_indices[int(np.argmax(probs[pos_indices]))])
        else:
            best_idx = int(np.argmax(probs))

        best_name = (
            self.class_names[best_idx]
            if best_idx < len(self.class_names)
            else f"class_{best_idx}"
        )

        return {
            "model_name": self.model_name,
            "logits": logits,
            "probabilities": probs,
            "thresholds": thresholds,
            "predicted_positives": positives,
            "predicted_classes": predicted_classes,
            "top_class_idx": best_idx,
            "top_class_name": best_name,
        }

    def _resolve_gradcam_target(
        self,
        target_layer: nn.Module | None = None,
        sequence_first: bool | None = None,
    ) -> tuple[nn.Module, str, bool]:
        if target_layer is not None:
            is_seq_first = (
                bool(sequence_first)
                if sequence_first is not None
                else isinstance(self.model, (ECGMamba1D, ECGHybridResNetMambaMLP))
            )
            return target_layer, type(target_layer).__name__, is_seq_first

        if isinstance(self.model, ECGResNet1D):
            return self.model.stage4, "stage4", False
        if isinstance(self.model, ECGMamba1D):
            return self.model.final_norm, "final_norm", True
        if isinstance(self.model, ECGHybridResNetMambaMLP):
            return self.model.final_norm, "final_norm", True
        if isinstance(self.model, ECGMLP):
            raise TypeError(
                "ECGMLP não possui mapa temporal convolucional/sequencial para Grad-CAM 1D. "
                "Utilize 'integrated_gradients' ou 'lead_occlusion'."
            )
        raise ValueError(
            f"Grad-CAM 1D não possui camada padrão configurada para '{self.model_name}'. "
            "Passe `target_layer` explicitamente ou use 'integrated_gradients'/'lead_occlusion'."
        )

    def gradcam_1d(
        self,
        signal: torch.Tensor | np.ndarray,
        class_target: int | str,
        target_layer: nn.Module | None = None,
        sequence_first: bool | None = None,
        apply_standardize: bool = False,
    ) -> ExplanationResult:
        """Calcula Grad-CAM 1D temporal `(L,)` sobre a camada alvo para uma patologia.

        Nota clínica: como o stem/tokenizer funde as 12 derivações na entrada, o mapa
        resultante representa a saliência temporal compartilhada `(L,)` (em qual
        batimento/segmento do ciclo cardíaco a rede focou). Para importância separada
        por derivação, combine com `integrated_gradients` ou `lead_occlusion`.
        """
        layer, layer_name, is_seq_first = self._resolve_gradcam_target(
            target_layer=target_layer,
            sequence_first=sequence_first,
        )
        class_idx, class_name = resolve_class_index(class_target, self.class_names)
        x = self._prepare_input(signal, apply_standardize=apply_standardize)
        seq_len = int(x.shape[-1])

        activations_box: list[torch.Tensor] = []
        gradients_box: list[torch.Tensor] = []

        def _forward_hook(
            _module: nn.Module,
            _inputs: tuple[torch.Tensor, ...],
            output: torch.Tensor,
        ) -> None:
            activations_box.append(output.detach())

        def _backward_hook(
            _module: nn.Module,
            _grad_input: Any,
            grad_output: Any,
        ) -> None:
            if isinstance(grad_output, tuple):
                if grad_output and isinstance(grad_output[0], torch.Tensor):
                    gradients_box.append(grad_output[0].detach())
            elif isinstance(grad_output, torch.Tensor):
                gradients_box.append(grad_output.detach())

        self.model.eval()
        fwd_handle = layer.register_forward_hook(_forward_hook)
        bwd_handle = layer.register_full_backward_hook(_backward_hook)

        try:
            self.model.zero_grad(set_to_none=True)
            with torch.enable_grad():
                x_req = x.detach().requires_grad_(True)
                logits = self.model(x_req)
                target_logit_t = logits[0, class_idx]
                target_logit_t.backward()
        finally:
            fwd_handle.remove()
            bwd_handle.remove()
            self.model.zero_grad(set_to_none=True)

        if not activations_box or not gradients_box:
            raise RuntimeError(
                f"Falha ao capturar ativações/gradientes na camada '{layer_name}' durante Grad-CAM 1D."
            )

        act = activations_box[0][0].float()
        grad = gradients_box[0][0].float()
        if act.dim() != 2 or grad.dim() != 2:
            raise ValueError(
                f"Ativação esperada em 2D (C, T) ou (T, C) após remover batch, recebeu {tuple(act.shape)}."
            )

        if is_seq_first:
            # (T', C) -> (C, T')
            act = act.transpose(0, 1)
            grad = grad.transpose(0, 1)

        raw_steps = int(act.shape[-1])
        channel_weights = grad.mean(dim=-1, keepdim=True)  # (C, 1)
        cam_low = F.relu((channel_weights * act).sum(dim=0))  # (T',)

        cam_up = (
            F.interpolate(
                cam_low.view(1, 1, -1),
                size=seq_len,
                mode="linear",
                align_corners=False,
            )
            .squeeze()
            .cpu()
            .numpy()
        )
        temporal_importance = _normalize_01(cam_up)

        logit_val = float(target_logit_t.detach().cpu().item())
        prob_val = float(torch.sigmoid(target_logit_t.detach().cpu()).item())
        th_val = self._threshold_for(class_idx)

        return ExplanationResult(
            model_name=self.model_name,
            method="gradcam",
            class_idx=class_idx,
            class_name=class_name,
            logit=logit_val,
            probability=prob_val,
            threshold=th_val,
            predicted_positive=(prob_val >= th_val),
            temporal_importance=temporal_importance,
            attribution_map=None,
            lead_importance=None,
            lead_signed_scores=None,
            metadata={
                "target_layer": layer_name,
                "raw_feature_steps": raw_steps,
                "is_temporal_only": True,
                "note": "Mapa temporal compartilhado pelas 12 derivações (Grad-CAM 1D).",
            },
        )

    def integrated_gradients(
        self,
        signal: torch.Tensor | np.ndarray,
        class_target: int | str,
        n_steps: int = 32,
        baseline: torch.Tensor | np.ndarray | None = None,
        step_batch_size: int = 16,
        apply_standardize: bool = False,
    ) -> ExplanationResult:
        """Calcula Integrated Gradients `(12, L)` com regra trapezoidal sobre baseline `0 mV`."""
        if n_steps < 2:
            raise ValueError(f"`n_steps` deve ser >= 2, recebeu {n_steps}.")

        class_idx, class_name = resolve_class_index(class_target, self.class_names)
        x = self._prepare_input(signal, apply_standardize=apply_standardize)
        base = (
            torch.zeros_like(x)
            if baseline is None
            else self._prepare_input(baseline, apply_standardize=apply_standardize)
        )
        diff = x - base

        # Regra trapezoidal com n_steps + 1 pontos em [0, 1]
        alphas = torch.linspace(0.0, 1.0, steps=n_steps + 1, device=self.device)
        trap_weights = torch.ones(n_steps + 1, device=self.device, dtype=torch.float32)
        trap_weights[0] = 0.5
        trap_weights[-1] = 0.5
        trap_weights = trap_weights / float(n_steps)

        weighted_grads = torch.zeros_like(x[0], dtype=torch.float32)
        baseline_logit = 0.0
        input_logit = 0.0

        self.model.eval()
        total_points = n_steps + 1
        batch_step = max(1, int(step_batch_size))

        for start in range(0, total_points, batch_step):
            end = min(total_points, start + batch_step)
            a_chunk = alphas[start:end].view(-1, 1, 1)
            w_chunk = trap_weights[start:end].view(-1, 1, 1)

            scaled_inputs = (base + a_chunk * diff).detach().requires_grad_(True)
            with torch.enable_grad():
                logits = self.model(scaled_inputs)
                target_logits = logits[:, class_idx]
                grads = torch.autograd.grad(
                    outputs=target_logits.sum(),
                    inputs=scaled_inputs,
                    create_graph=False,
                    retain_graph=False,
                )[0]

            if start == 0:
                baseline_logit = float(target_logits[0].detach().cpu().item())
            if end == total_points:
                input_logit = float(target_logits[-1].detach().cpu().item())

            weighted_grads += (grads.detach().float() * w_chunk).sum(dim=0)

        ig_tensor = (diff[0].float() * weighted_grads).detach().cpu()
        ig_np = ig_tensor.numpy().astype(np.float32)  # (12, L)

        # Verificação do axioma de completude: sum(IG) ~= f(x) - f(baseline)
        logit_diff = input_logit - baseline_logit
        ig_sum = float(ig_np.sum())
        convergence_delta = abs(logit_diff - ig_sum)
        rel_error = convergence_delta / (abs(logit_diff) + 1e-8)

        temporal_raw = np.abs(ig_np).sum(axis=0)  # (L,)
        temporal_importance = _normalize_01(temporal_raw)
        lead_abs = np.abs(ig_np).sum(axis=1)  # (12,)
        lead_importance = _normalize_distribution(lead_abs)
        lead_signed = ig_np.sum(axis=1).astype(np.float32)  # (12,)

        prob_val = float(torch.sigmoid(torch.tensor(input_logit)).item())
        th_val = self._threshold_for(class_idx)

        return ExplanationResult(
            model_name=self.model_name,
            method="integrated_gradients",
            class_idx=class_idx,
            class_name=class_name,
            logit=input_logit,
            probability=prob_val,
            threshold=th_val,
            predicted_positive=(prob_val >= th_val),
            temporal_importance=temporal_importance,
            attribution_map=ig_np,
            lead_importance=lead_importance,
            lead_signed_scores=lead_signed,
            metadata={
                "n_steps": n_steps,
                "baseline_type": "zero_isoelectric_mv"
                if baseline is None
                else "custom",
                "baseline_logit": baseline_logit,
                "logit_diff": logit_diff,
                "attribution_sum": ig_sum,
                "convergence_delta": convergence_delta,
                "relative_convergence_error": rel_error,
                "is_temporal_only": False,
            },
        )

    def lead_occlusion(
        self,
        signal: torch.Tensor | np.ndarray,
        class_target: int | str,
        baseline_value: float = 0.0,
        apply_standardize: bool = False,
    ) -> ExplanationResult:
        """Executa oclusão contrafactual por derivação em um único lote `(13, 12, L)`."""
        class_idx, class_name = resolve_class_index(class_target, self.class_names)
        x = self._prepare_input(signal, apply_standardize=apply_standardize)
        n_leads = int(x.shape[1])

        batch = x.repeat(n_leads + 1, 1, 1)
        for lead_idx in range(n_leads):
            batch[lead_idx + 1, lead_idx, :] = float(baseline_value)

        self.model.eval()
        with torch.no_grad():
            logits_all = self.model(batch)[:, class_idx].float().cpu().numpy()
            probs_all = (
                torch.sigmoid(torch.from_numpy(logits_all)).numpy().astype(np.float32)
            )

        orig_logit = float(logits_all[0])
        orig_prob = float(probs_all[0])
        occ_logits = logits_all[1:]
        occ_probs = probs_all[1:]

        delta_prob = (orig_prob - occ_probs).astype(np.float32)
        delta_logit = (orig_logit - occ_logits).astype(np.float32)

        pos_deltas = np.maximum(delta_prob, 0.0)
        if float(pos_deltas.sum()) > 1e-12:
            lead_importance = _normalize_distribution(pos_deltas)
        else:
            lead_importance = _normalize_distribution(np.abs(delta_prob))

        th_val = self._threshold_for(class_idx)

        return ExplanationResult(
            model_name=self.model_name,
            method="lead_occlusion",
            class_idx=class_idx,
            class_name=class_name,
            logit=orig_logit,
            probability=orig_prob,
            threshold=th_val,
            predicted_positive=(orig_prob >= th_val),
            temporal_importance=None,
            attribution_map=None,
            lead_importance=lead_importance,
            lead_signed_scores=delta_prob,
            metadata={
                "baseline_value": float(baseline_value),
                "lead_delta_logit": delta_logit.tolist(),
                "occluded_probabilities": occ_probs.tolist(),
                "is_temporal_only": False,
            },
        )

    def explain(
        self,
        signal: torch.Tensor | np.ndarray,
        class_target: int | str,
        method: str = "integrated_gradients",
        ig_steps: int = 32,
        step_batch_size: int = 16,
        apply_standardize: bool = False,
    ) -> ExplanationResult:
        """Despacha o cálculo de atribuição pelo nome do método."""
        normalized = method.lower().strip()
        if normalized in {"gradcam", "grad-cam", "grad_cam"}:
            return self.gradcam_1d(
                signal=signal,
                class_target=class_target,
                apply_standardize=apply_standardize,
            )
        if normalized in {"ig", "integrated_gradients", "integrated-gradients"}:
            return self.integrated_gradients(
                signal=signal,
                class_target=class_target,
                n_steps=ig_steps,
                step_batch_size=step_batch_size,
                apply_standardize=apply_standardize,
            )
        if normalized in {"occlusion", "lead_occlusion", "lead-occlusion"}:
            return self.lead_occlusion(
                signal=signal,
                class_target=class_target,
                apply_standardize=apply_standardize,
            )
        raise ValueError(
            f"Método XAI '{method}' não reconhecido. Opções válidas: {VALID_XAI_METHODS}."
        )

    def explain_all(
        self,
        signal: torch.Tensor | np.ndarray,
        class_target: int | str,
        ig_steps: int = 32,
        step_batch_size: int = 16,
        apply_standardize: bool = False,
    ) -> dict[str, ExplanationResult]:
        """Executa todos os métodos suportados pela arquitetura atual para o exame."""
        results: dict[str, ExplanationResult] = {}
        for method in self.supported_methods:
            results[method] = self.explain(
                signal=signal,
                class_target=class_target,
                method=method,
                ig_steps=ig_steps,
                step_batch_size=step_batch_size,
                apply_standardize=apply_standardize,
            )
        return results


__all__ = [
    "VALID_XAI_METHODS",
    "ECGExplainer",
    "ExplanationResult",
    "LoadedModelBundle",
    "apply_signal_standardization",
    "canonical_model_key",
    "load_xai_model",
    "resolve_checkpoint_path",
    "resolve_class_index",
    "smooth_1d",
]
