"""
data_fetcher.py
───────────────
Ingesta de datos en tiempo real desde Polymarket CLOB API y Binance WebSocket.
En modo simulación genera Order Flow sintético con estadísticas realistas.

Fuentes de datos:
  - Polymarket: precio de la acción (P(H) prior bayesiano)
  - Binance:    Order Flow + Volume Delta (Evidencia E)
"""

import asyncio
import json
import logging
import random
import time
from dataclasses import dataclass, field
from typing import Optional
import numpy as np

logger = logging.getLogger(__name__)


# ─── Estructuras de datos ────────────────────────────────────────────────────

@dataclass
class MarketTick:
    """Snapshot de precio de Polymarket en un instante."""
    timestamp: float
    market_id: str
    yes_price: float        # P(H) — probabilidad implícita (0 a 1)
    no_price: float
    bid: float
    ask: float
    spread: float = field(init=False)

    def __post_init__(self):
        self.spread = self.ask - self.bid


@dataclass
class OrderFlowTick:
    """Señal de flujo de órdenes desde Binance (Evidencia E)."""
    timestamp: float
    symbol: str             # BTC/ETH
    volume_delta: float     # compras - ventas en la ventana
    trade_count: int
    avg_trade_size: float
    is_institutional: bool  # True si avg_trade_size > umbral institucional
    price_impact: float     # cambio de precio % en la ventana


@dataclass
class MarketState:
    """Estado consolidado del mercado — entrada al motor bayesiano."""
    tick: MarketTick
    order_flow: OrderFlowTick
    historical_volume_delta: list[float]  # ventana histórica para σ


# ─── Simulador de datos (modo SIMULATION) ────────────────────────────────────

class MarketSimulator:
    """
    Genera datos sintéticos realistas de Polymarket + Binance.
    Emula microestructura de mercado:
      - Precio con drift + mean reversion + jumps ocasionales
      - Order flow con régimen normal y spikes institucionales
    """

    def __init__(self, config: dict):
        self.config = config
        self.yes_price = config.get("initial_yes_price", 0.52)
        self.btc_price = 65_000.0
        self.vol_delta_history: list[float] = []
        self.tick_count = 0

        # Parámetros de microestructura
        self.drift = 0.0001          # deriva leve hacia arriba
        self.vol = 0.008             # volatilidad por tick
        self.mean_reversion = 0.05   # fuerza de reversión a 0.5
        self.jump_prob = 0.03        # probabilidad de salto institucional
        self.jump_size = 0.04        # tamaño del salto

        # Simular historial inicial (100 ticks)
        for _ in range(100):
            self.vol_delta_history.append(
                np.random.normal(0, config.get("vol_delta_std", 150_000))
            )

        logger.info("MarketSimulator inicializado — modo SIMULACIÓN activo")

    def _next_yes_price(self) -> float:
        """Geometric Brownian Motion con mean reversion y jumps."""
        # Wiener process
        dW = np.random.normal(0, 1)
        reversion = self.mean_reversion * (0.5 - self.yes_price)
        shock = self.vol * dW + self.drift + reversion

        # Jump ocasional (noticias / movimiento institucional)
        if random.random() < self.jump_prob:
            direction = 1 if random.random() > 0.5 else -1
            shock += direction * self.jump_size
            logger.debug(f"Jump detectado: {direction * self.jump_size:+.3f}")

        new_price = self.yes_price + shock
        return float(np.clip(new_price, 0.01, 0.99))

    def _next_order_flow(self) -> tuple[float, bool]:
        """
        Genera Volume Delta.
        Con probabilidad 8% simula orden institucional (>2σ).
        """
        std = np.std(self.vol_delta_history[-50:]) if len(self.vol_delta_history) >= 50 else 150_000

        is_institutional = random.random() < 0.08
        if is_institutional:
            # Orden institucional: 2.5-4σ en dirección aleatoria
            magnitude = random.uniform(2.5, 4.0) * std
            direction = 1 if random.random() > 0.45 else -1  # leve sesgo alcista
            vol_delta = direction * magnitude
        else:
            vol_delta = np.random.normal(0, std * 0.6)

        return float(vol_delta), is_institutional

    async def get_market_tick(self) -> MarketTick:
        """Genera siguiente tick de Polymarket."""
        self.yes_price = self._next_yes_price()
        spread = random.uniform(0.01, 0.03)
        half_spread = spread / 2

        return MarketTick(
            timestamp=time.time(),
            market_id=self.config.get("market_id", "BTC-25k-SIM"),
            yes_price=self.yes_price,
            no_price=round(1 - self.yes_price, 4),
            bid=round(self.yes_price - half_spread, 4),
            ask=round(self.yes_price + half_spread, 4),
        )

    async def get_order_flow_tick(self) -> OrderFlowTick:
        """Genera siguiente tick de Order Flow de Binance."""
        vol_delta, is_institutional = self._next_order_flow()
        self.vol_delta_history.append(vol_delta)

        # Mantener ventana de 200 ticks
        if len(self.vol_delta_history) > 200:
            self.vol_delta_history.pop(0)

        avg_size = abs(vol_delta) / max(random.randint(5, 40), 1)
        price_impact = (vol_delta / 1_000_000) * 0.1  # impacto en % simplificado

        return OrderFlowTick(
            timestamp=time.time(),
            symbol=self.config.get("symbol", "BTCUSDT"),
            volume_delta=round(vol_delta, 2),
            trade_count=random.randint(5, 80),
            avg_trade_size=round(avg_size, 2),
            is_institutional=is_institutional,
            price_impact=round(price_impact, 6),
        )

    async def get_market_state(self) -> MarketState:
        """Combina tick + order flow en estado consolidado."""
        tick = await self.get_market_tick()
        order_flow = await self.get_order_flow_tick()
        self.tick_count += 1

        return MarketState(
            tick=tick,
            order_flow=order_flow,
            historical_volume_delta=self.vol_delta_history[-100:].copy(),
        )


# ─── Cliente real (modo LIVE) ─────────────────────────────────────────────────

class PolymarketDataFetcher:
    """
    Cliente real para Polymarket CLOB API + Binance WebSocket.
    Requiere API keys válidas. Usar en producción.
    """

    def __init__(self, config: dict):
        self.config = config
        self.polymarket_api_key = config.get("polymarket_api_key")
        self.binance_ws_url = "wss://stream.binance.com:9443/ws"
        self._connected = False

    async def connect(self):
        """Establece conexiones WebSocket."""
        # En producción: conectar a Polymarket CLOB y Binance WS
        # Ejemplo endpoint Polymarket: https://clob.polymarket.com
        raise NotImplementedError(
            "Modo LIVE requiere API keys reales. "
            "Usa SIMULATION_MODE=True para desarrollo."
        )

    async def get_market_state(self) -> MarketState:
        raise NotImplementedError("Modo LIVE no implementado en esta versión.")


# ─── Factory ─────────────────────────────────────────────────────────────────

def create_data_fetcher(config: dict):
    """
    Retorna el fetcher correcto según configuración.
    SIMULATION_MODE=True → MarketSimulator (sin API keys)
    SIMULATION_MODE=False → PolymarketDataFetcher (producción)
    """
    if config.get("simulation_mode", True):
        logger.info("Modo: SIMULACIÓN — no se requieren API keys")
        return MarketSimulator(config)
    else:
        logger.info("Modo: LIVE — conectando a APIs reales")
        return PolymarketDataFetcher(config)
