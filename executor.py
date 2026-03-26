"""
executor.py
───────────
Gestión de ejecución de órdenes en Polymarket (red Polygon).

Modo SIMULACIÓN: registra órdenes en memoria, calcula P&L simulado.
Modo LIVE:       firma transacciones en Polygon via web3.py.

Seguridad:
  - La clave privada NUNCA se hardcodea: se lee desde variable de entorno.
  - Las transacciones se firman localmente (no se envía la clave a ningún servidor).
"""

import asyncio
import logging
import os
import time
import uuid
from dataclasses import dataclass, field
from enum import Enum
from typing import Optional
import numpy as np

from logic import BayesianUpdate

logger = logging.getLogger(__name__)


# ─── Enums y tipos ────────────────────────────────────────────────────────────

class OrderSide(Enum):
    BUY  = "BUY"   # Long / Yes
    SELL = "SELL"  # Short / No


class OrderStatus(Enum):
    PENDING   = "PENDING"
    FILLED    = "FILLED"
    PARTIAL   = "PARTIAL"
    REJECTED  = "REJECTED"
    CANCELLED = "CANCELLED"


# ─── Estructuras ──────────────────────────────────────────────────────────────

@dataclass
class Order:
    """Orden enviada a Polymarket."""
    order_id: str
    timestamp: float
    market_id: str
    side: OrderSide
    price: float            # precio límite (probabilidad 0-1)
    size_usdc: float        # tamaño en USDC
    kelly_fraction: float
    bayesian_posterior: float
    bayesian_edge: float
    status: OrderStatus = OrderStatus.PENDING
    fill_price: Optional[float] = None
    fill_timestamp: Optional[float] = None
    pnl: Optional[float] = None
    tx_hash: Optional[str] = None


@dataclass
class Portfolio:
    """Estado del portafolio."""
    initial_bankroll: float
    current_bankroll: float
    total_trades: int = 0
    winning_trades: int = 0
    total_pnl: float = 0.0
    open_positions: list[Order] = field(default_factory=list)
    closed_positions: list[Order] = field(default_factory=list)
    rejected_orders: int = 0

    @property
    def win_rate(self) -> float:
        if self.total_trades == 0:
            return 0.0
        return self.winning_trades / self.total_trades

    @property
    def roi(self) -> float:
        return (self.current_bankroll - self.initial_bankroll) / self.initial_bankroll

    @property
    def avg_pnl_per_trade(self) -> float:
        if self.total_trades == 0:
            return 0.0
        return self.total_pnl / self.total_trades


# ─── Validador de órdenes ─────────────────────────────────────────────────────

class OrderValidator:
    """
    Valida que una orden sea ejecutable antes de enviarla.
    Filtra: spreads amplios, liquidez insuficiente, tamaños mínimos.
    """

    def __init__(self, config: dict):
        self.max_spread       = config.get("max_spread", 0.05)
        self.min_order_usdc   = config.get("min_order_usdc", 5.0)
        self.max_order_usdc   = config.get("max_order_usdc", 500.0)
        self.min_edge         = config.get("min_edge_to_execute", 0.05)

    def validate(
        self,
        update: BayesianUpdate,
        spread: float,
        bankroll: float,
    ) -> tuple[bool, str]:
        """
        Retorna (es_válida, razón_del_rechazo).
        """
        # Spread demasiado amplio → coste de transacción destruye el edge
        if spread > self.max_spread:
            return False, f"Spread {spread:.3f} > máximo {self.max_spread:.3f}"

        # Edge insuficiente
        if abs(update.edge) < self.min_edge:
            return False, f"Edge {update.edge:+.4f} insuficiente (mín {self.min_edge})"

        # Tamaño de orden
        order_size = bankroll * update.kelly_fraction
        if order_size < self.min_order_usdc:
            return False, f"Tamaño {order_size:.2f} USDC < mínimo {self.min_order_usdc}"
        if order_size > self.max_order_usdc:
            return False, f"Tamaño {order_size:.2f} USDC > máximo {self.max_order_usdc}"

        # Kelly no recomendado
        if not update.kelly_recommended:
            return False, "Kelly no recomienda esta apuesta"

        return True, "OK"


# ─── Ejecutor en Simulación ───────────────────────────────────────────────────

class SimulatedExecutor:
    """
    Ejecutor simulado — registra órdenes y calcula P&L sin dinero real.
    Simula fills con probabilidad basada en el posterior bayesiano.
    """

    def __init__(self, config: dict):
        self.config = config
        self.portfolio = Portfolio(
            initial_bankroll=config.get("initial_bankroll_usdc", 1000.0),
            current_bankroll=config.get("initial_bankroll_usdc", 1000.0),
        )
        self.validator = OrderValidator(config)
        logger.info(
            f"SimulatedExecutor inicializado | "
            f"Bankroll: ${self.portfolio.current_bankroll:.2f} USDC"
        )

    async def create_order(
        self,
        update: BayesianUpdate,
        market_id: str,
        spread: float,
    ) -> Optional[Order]:
        """
        Intenta crear y ejecutar una orden simulada.
        """
        # ── Validación ─────────────────────────────────────────────────────
        is_valid, reason = self.validator.validate(
            update, spread, self.portfolio.current_bankroll
        )
        if not is_valid:
            logger.debug(f"Orden rechazada: {reason}")
            self.portfolio.rejected_orders += 1
            return None

        # ── Determinar lado ────────────────────────────────────────────────
        if update.edge_direction == "LONG":
            side = OrderSide.BUY
            price = update.prior + spread / 2  # ask
        else:
            side = OrderSide.SELL
            price = update.prior - spread / 2  # bid

        price = float(np.clip(price, 0.01, 0.99))
        size_usdc = self.portfolio.current_bankroll * update.kelly_fraction

        order = Order(
            order_id=str(uuid.uuid4())[:8],
            timestamp=time.time(),
            market_id=market_id,
            side=side,
            price=round(price, 4),
            size_usdc=round(size_usdc, 2),
            kelly_fraction=update.kelly_fraction,
            bayesian_posterior=update.posterior,
            bayesian_edge=update.edge,
        )

        # ── Simular fill ───────────────────────────────────────────────────
        await self._simulate_fill(order, update)

        # ── Actualizar portafolio ──────────────────────────────────────────
        self._update_portfolio(order)

        logger.info(
            f"{'✅' if order.status == OrderStatus.FILLED else '❌'} "
            f"Orden {order.order_id} | {order.side.value} | "
            f"${order.size_usdc:.2f} @ {order.price:.4f} | "
            f"P&L: {order.pnl:+.2f}" if order.pnl is not None
            else f"Orden {order.order_id} | {order.side.value} pendiente"
        )

        return order

    async def _simulate_fill(self, order: Order, update: BayesianUpdate):
        """
        Simula el resultado de la orden.
        La probabilidad de ganar = posterior bayesiano.
        """
        await asyncio.sleep(0.01)  # latencia simulada

        # El mercado "resuelve" con probabilidad = posterior
        market_resolves_yes = np.random.random() < update.posterior

        order.fill_price = order.price
        order.fill_timestamp = time.time()
        order.status = OrderStatus.FILLED

        if order.side == OrderSide.BUY:
            if market_resolves_yes:
                # Ganamos: recibimos 1.0 USDC por cada contrato
                payout = order.size_usdc / order.price
                order.pnl = payout - order.size_usdc
            else:
                order.pnl = -order.size_usdc
        else:  # SELL / No
            if not market_resolves_yes:
                payout = order.size_usdc / (1 - order.price)
                order.pnl = payout - order.size_usdc
            else:
                order.pnl = -order.size_usdc

    def _update_portfolio(self, order: Order):
        if order.status == OrderStatus.FILLED and order.pnl is not None:
            self.portfolio.current_bankroll += order.pnl
            self.portfolio.total_pnl       += order.pnl
            self.portfolio.total_trades    += 1
            if order.pnl > 0:
                self.portfolio.winning_trades += 1
            self.portfolio.closed_positions.append(order)

    def get_stats(self) -> dict:
        return {
            "bankroll_inicial": self.portfolio.initial_bankroll,
            "bankroll_actual":  round(self.portfolio.current_bankroll, 2),
            "roi_%":            round(self.portfolio.roi * 100, 2),
            "total_trades":     self.portfolio.total_trades,
            "win_rate_%":       round(self.portfolio.win_rate * 100, 1),
            "pnl_total":        round(self.portfolio.total_pnl, 2),
            "pnl_promedio":     round(self.portfolio.avg_pnl_per_trade, 2),
            "ordenes_rechazadas": self.portfolio.rejected_orders,
        }


# ─── Ejecutor en Producción (Web3/Polygon) ────────────────────────────────────

class PolymarketExecutor:
    """
    Ejecutor real vía Polygon Network + Polymarket CLOB API.

    Seguridad:
      PRIVATE_KEY se lee exclusivamente desde variable de entorno.
      Nunca se pasa como parámetro ni se loguea.
    """

    def __init__(self, config: dict):
        self.config = config
        self._private_key = os.environ.get("POLYMARKET_PRIVATE_KEY")
        self._api_key     = os.environ.get("POLYMARKET_API_KEY")
        self._rpc_url     = os.environ.get("POLYGON_RPC_URL", "https://polygon-rpc.com")

        if not self._private_key:
            raise EnvironmentError(
                "POLYMARKET_PRIVATE_KEY no encontrada en variables de entorno. "
                "Ejecuta: export POLYMARKET_PRIVATE_KEY='0x...'"
            )

        self.validator = OrderValidator(config)
        # En producción: inicializar web3.py aquí
        # from web3 import Web3
        # self.w3 = Web3(Web3.HTTPProvider(self._rpc_url))

    async def create_order(self, update: BayesianUpdate, market_id: str, spread: float):
        raise NotImplementedError(
            "Ejecutor LIVE requiere configuración de Polygon y fondos USDC reales."
        )


# ─── Factory ──────────────────────────────────────────────────────────────────

def create_executor(config: dict):
    if config.get("simulation_mode", True):
        return SimulatedExecutor(config)
    else:
        return PolymarketExecutor(config)
