"""
logic.py
────────
Motor de inferencia bayesiana para predicción de movimientos de precio.

Fórmula central:
    P(H|E) = P(E|H) * P(H) / P(E)

Donde:
    P(H)    = precio actual de la acción en Polymarket (prior)
    P(E|H)  = verosimilitud del Order Flow dado que H es verdadero
    P(E)    = probabilidad marginal de la evidencia (normalizador)
    P(H|E)  = posterior — probabilidad revisada tras la evidencia
"""

import logging
import time
from dataclasses import dataclass, field
from typing import Optional
import numpy as np

from data_fetcher import MarketState, OrderFlowTick

logger = logging.getLogger(__name__)


# ─── Estructuras de salida ────────────────────────────────────────────────────

@dataclass
class BayesianUpdate:
    """Resultado completo de una actualización bayesiana."""
    timestamp: float

    # Componentes de la fórmula de Bayes
    prior: float            # P(H) — precio Polymarket antes de evidencia
    likelihood_h: float     # P(E|H) — verosimilitud si H es verdadero
    likelihood_not_h: float # P(E|¬H) — verosimilitud si H es falso
    marginal: float         # P(E) — normalizador
    posterior: float        # P(H|E) — probabilidad revisada

    # Análisis de la evidencia
    z_score: float          # desviaciones estándar del volume delta actual
    signal_strength: str    # STRONG / MODERATE / WEAK / NOISE
    signal_direction: str   # BULLISH / BEARISH / NEUTRAL

    # Edge calculado
    edge: float             # posterior - prior (ventaja estadística)
    edge_direction: str     # LONG / SHORT / NONE

    # Kelly
    kelly_fraction: float   # fracción óptima del bankroll a apostar
    kelly_recommended: bool # True si el edge supera umbrales mínimos


@dataclass
class InferenceHistory:
    """Ventana deslizante de las últimas N actualizaciones."""
    max_size: int = 50
    updates: list[BayesianUpdate] = field(default_factory=list)

    def add(self, update: BayesianUpdate):
        self.updates.append(update)
        if len(self.updates) > self.max_size:
            self.updates.pop(0)

    @property
    def recent_posteriors(self) -> list[float]:
        return [u.posterior for u in self.updates[-10:]]

    @property
    def recent_edges(self) -> list[float]:
        return [u.edge for u in self.updates[-10:]]

    @property
    def win_rate_estimate(self) -> float:
        """Estimación de win rate basada en edges positivos recientes."""
        if not self.updates:
            return 0.5
        wins = sum(1 for u in self.updates if u.edge > 0)
        return wins / len(self.updates)


# ─── Motor Bayesiano ──────────────────────────────────────────────────────────

class BayesianInference:
    """
    Calcula P(H|E) usando Order Flow como evidencia.

    Hipótesis H: "el precio de Polymarket subirá en el próximo período"
    Evidencia E: "el Volume Delta actual supera N desviaciones estándar"

    La verosimilitud P(E|H) se modela así:
      - Si hay Order Flow alcista fuerte (z > 2σ), es más probable que H sea cierto
      - Si hay Order Flow bajista fuerte (z < -2σ), es más probable que ¬H sea cierto
      - Si el Order Flow es ruido (|z| < 1σ), no actualiza significativamente el prior
    """

    def __init__(self, config: dict):
        self.config = config

        # Umbrales de señal
        self.sigma_threshold    = config.get("sigma_threshold", 2.0)
        self.strong_threshold   = config.get("strong_threshold", 3.0)

        # Verosimilitudes base (calibradas empíricamente)
        # P(E_fuerte_alcista | H=True) = 0.75 → si va a subir, es probable ver OF alcista
        self.likelihood_strong_bullish_given_H     = 0.75
        self.likelihood_strong_bullish_given_not_H = 0.25
        self.likelihood_strong_bearish_given_H     = 0.20
        self.likelihood_strong_bearish_given_not_H = 0.80
        self.likelihood_moderate_given_H           = 0.60
        self.likelihood_moderate_given_not_H       = 0.40
        self.likelihood_noise_given_H              = 0.50  # no informa
        self.likelihood_noise_given_not_H          = 0.50

        # Umbrales de edge para ejecución
        self.long_threshold  = config.get("long_threshold",  0.08)
        self.short_threshold = config.get("short_threshold", 0.12)

        # Kelly
        self.max_kelly_fraction = config.get("max_kelly_fraction", 0.25)
        self.kelly_win_rate_default = 0.55  # conservador

        # Historial
        self.history = InferenceHistory(max_size=100)

        logger.info(
            f"BayesianInference inicializado — "
            f"σ umbral: {self.sigma_threshold} | "
            f"Long edge: +{self.long_threshold} | "
            f"Short edge: -{self.short_threshold}"
        )

    def _compute_z_score(self, volume_delta: float, historical: list[float]) -> float:
        """
        Calcula cuántas desviaciones estándar está el volume delta actual
        respecto a su distribución histórica.
        """
        if len(historical) < 10:
            return 0.0

        mu  = np.mean(historical)
        std = np.std(historical)

        if std < 1e-8:  # evitar división por cero
            return 0.0

        return float((volume_delta - mu) / std)

    def _classify_signal(self, z_score: float) -> tuple[str, str]:
        """
        Clasifica la señal por fuerza y dirección.
        Returns: (strength, direction)
        """
        abs_z = abs(z_score)

        # Fuerza
        if abs_z >= self.strong_threshold:
            strength = "STRONG"
        elif abs_z >= self.sigma_threshold:
            strength = "MODERATE"
        elif abs_z >= 1.0:
            strength = "WEAK"
        else:
            strength = "NOISE"

        # Dirección
        if z_score > 0.5:
            direction = "BULLISH"
        elif z_score < -0.5:
            direction = "BEARISH"
        else:
            direction = "NEUTRAL"

        return strength, direction

    def _compute_likelihood(
        self, strength: str, direction: str
    ) -> tuple[float, float]:
        """
        Retorna (P(E|H), P(E|¬H)) según la señal observada.

        La asimetría en los umbrales de ejecución (long +0.08, short -0.12)
        refleja que los mercados de predicción tienen sesgo alcista natural.
        """
        if strength == "STRONG" and direction == "BULLISH":
            return self.likelihood_strong_bullish_given_H, self.likelihood_strong_bullish_given_not_H

        elif strength == "STRONG" and direction == "BEARISH":
            return self.likelihood_strong_bearish_given_H, self.likelihood_strong_bearish_given_not_H

        elif strength == "MODERATE" and direction == "BULLISH":
            return self.likelihood_moderate_given_H, self.likelihood_moderate_given_not_H

        elif strength == "MODERATE" and direction == "BEARISH":
            return self.likelihood_moderate_given_not_H, self.likelihood_moderate_given_H  # invertido

        else:  # WEAK o NOISE
            return self.likelihood_noise_given_H, self.likelihood_noise_given_not_H

    def _kelly_criterion(
        self, posterior: float, prior: float, edge: float
    ) -> float:
        """
        Criterio de Kelly fraccionario para position sizing.

        Kelly completo: f* = (p*b - q) / b
        Donde:
            p = probabilidad de ganar (posterior)
            q = probabilidad de perder (1 - posterior)
            b = odds (aproximado como 1/prior - 1 para mercados de predicción)

        Usamos Kelly/4 (quarter Kelly) para mayor conservadurismo.
        """
        if prior <= 0.01 or prior >= 0.99:
            return 0.0

        p = posterior
        q = 1 - posterior

        # Odds implícitos de Polymarket
        b = (1 / prior) - 1 if edge > 0 else (1 / (1 - prior)) - 1

        if b <= 0:
            return 0.0

        kelly_full = (p * b - q) / b
        kelly_quarter = kelly_full / 4  # conservador

        # Nunca apostar más del max configurado
        return float(np.clip(kelly_quarter, 0.0, self.max_kelly_fraction))

    def update(self, state: MarketState) -> BayesianUpdate:
        """
        Ejecuta una actualización bayesiana completa con el estado del mercado.

        Pasos:
        1. Extraer prior P(H) del precio de Polymarket
        2. Calcular z-score del Order Flow actual
        3. Clasificar la señal (fuerza + dirección)
        4. Obtener verosimilitudes P(E|H) y P(E|¬H)
        5. Aplicar fórmula de Bayes para obtener posterior P(H|E)
        6. Calcular edge y Kelly
        """
        prior = state.tick.yes_price
        vol_delta = state.order_flow.volume_delta
        historical = state.historical_volume_delta

        # ── Paso 1: z-score ────────────────────────────────────────────────
        z_score = self._compute_z_score(vol_delta, historical)

        # ── Paso 2: clasificar señal ───────────────────────────────────────
        strength, direction = self._classify_signal(z_score)

        # ── Paso 3: verosimilitudes ────────────────────────────────────────
        likelihood_h, likelihood_not_h = self._compute_likelihood(strength, direction)

        # ── Paso 4: Fórmula de Bayes ───────────────────────────────────────
        # P(E) = P(E|H)*P(H) + P(E|¬H)*P(¬H)
        marginal = likelihood_h * prior + likelihood_not_h * (1 - prior)

        if marginal < 1e-10:
            posterior = prior  # sin evidencia, mantener prior
        else:
            # P(H|E) = P(E|H) * P(H) / P(E)
            posterior = (likelihood_h * prior) / marginal

        posterior = float(np.clip(posterior, 0.01, 0.99))

        # ── Paso 5: Edge ───────────────────────────────────────────────────
        edge = posterior - prior

        if edge > self.long_threshold:
            edge_direction = "LONG"
        elif edge < -self.short_threshold:
            edge_direction = "SHORT"
        else:
            edge_direction = "NONE"

        # ── Paso 6: Kelly ──────────────────────────────────────────────────
        kelly = self._kelly_criterion(posterior, prior, edge)
        kelly_recommended = edge_direction != "NONE" and kelly > 0.01

        # ── Construir resultado ────────────────────────────────────────────
        update = BayesianUpdate(
            timestamp=time.time(),
            prior=round(prior, 4),
            likelihood_h=round(likelihood_h, 4),
            likelihood_not_h=round(likelihood_not_h, 4),
            marginal=round(marginal, 6),
            posterior=round(posterior, 4),
            z_score=round(z_score, 3),
            signal_strength=strength,
            signal_direction=direction,
            edge=round(edge, 4),
            edge_direction=edge_direction,
            kelly_fraction=round(kelly, 4),
            kelly_recommended=kelly_recommended,
        )

        self.history.add(update)

        logger.debug(
            f"Bayes update | prior={prior:.4f} → posterior={posterior:.4f} | "
            f"edge={edge:+.4f} | z={z_score:.2f} | signal={strength}/{direction}"
        )

        return update

    def get_consensus_signal(self, n: int = 5) -> Optional[str]:
        """
        Consenso de las últimas N actualizaciones.
        Retorna dirección solo si hay mayoría clara (≥60%).
        """
        if len(self.history.updates) < n:
            return None

        recent = self.history.updates[-n:]
        longs  = sum(1 for u in recent if u.edge_direction == "LONG")
        shorts = sum(1 for u in recent if u.edge_direction == "SHORT")

        threshold = n * 0.6

        if longs >= threshold:
            return "LONG"
        elif shorts >= threshold:
            return "SHORT"
        return None
