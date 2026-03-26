"""
main.py
───────
Bucle principal asíncrono del Polymarket Bayesian Quant Bot.

Ciclo: Escuchar → Calcular → Decidir → Ejecutar

Arquitectura asyncio:
  - Un task lee datos del mercado continuamente
  - Un task ejecuta el motor bayesiano
  - Un task imprime estadísticas periódicas
  - Todos comparten una Queue para comunicación sin locks
"""

import asyncio
import logging
import sys
import time
from datetime import datetime

from config import BOT_CONFIG
from data_fetcher import create_data_fetcher, MarketState
from logic import BayesianInference, BayesianUpdate
from executor import create_executor

# ─── Logging ──────────────────────────────────────────────────────────────────

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s │ %(levelname)-8s │ %(name)-20s │ %(message)s",
    datefmt="%H:%M:%S",
    handlers=[
        logging.StreamHandler(sys.stdout),
        logging.FileHandler("bot.log", mode="a"),
    ]
)
logger = logging.getLogger("main")


# ─── Display helpers ──────────────────────────────────────────────────────────

RESET  = "\033[0m"
GREEN  = "\033[92m"
RED    = "\033[91m"
YELLOW = "\033[93m"
CYAN   = "\033[96m"
BOLD   = "\033[1m"
DIM    = "\033[2m"

def color_edge(edge: float) -> str:
    if edge > 0.08:
        return f"{GREEN}{edge:+.4f}{RESET}"
    elif edge < -0.12:
        return f"{RED}{edge:+.4f}{RESET}"
    elif abs(edge) > 0.03:
        return f"{YELLOW}{edge:+.4f}{RESET}"
    return f"{DIM}{edge:+.4f}{RESET}"

def color_signal(strength: str, direction: str) -> str:
    if strength == "STRONG" and direction == "BULLISH":
        return f"{GREEN}{strength}/{direction}{RESET}"
    elif strength == "STRONG" and direction == "BEARISH":
        return f"{RED}{strength}/{direction}{RESET}"
    elif strength == "MODERATE":
        return f"{YELLOW}{strength}/{direction}{RESET}"
    return f"{DIM}{strength}/{direction}{RESET}"

def print_header():
    print(f"""
{BOLD}{CYAN}╔══════════════════════════════════════════════════════════════╗
║         POLYMARKET BAYESIAN QUANT BOT  v1.0                  ║
║         Estadística Bayesiana + Order Flow + Kelly           ║
╚══════════════════════════════════════════════════════════════╝{RESET}
    Mercado  : {BOT_CONFIG['market_id']}
    Símbolo  : {BOT_CONFIG['symbol']}
    Modo     : {'SIMULACIÓN 🟡' if BOT_CONFIG['simulation_mode'] else 'LIVE 🔴'}
    Bankroll : ${BOT_CONFIG['initial_bankroll_usdc']:.2f} USDC
    Edge Long: +{BOT_CONFIG['long_threshold']:.2f} | Edge Short: -{BOT_CONFIG['short_threshold']:.2f}
    σ umbral : {BOT_CONFIG['sigma_threshold']}σ
""")

def print_tick(tick_n: int, state: MarketState, update: BayesianUpdate):
    ts = datetime.fromtimestamp(update.timestamp).strftime("%H:%M:%S.%f")[:-3]
    print(
        f"  [{ts}] #{tick_n:04d} │ "
        f"P(H)={update.prior:.4f} → {BOLD}P(H|E)={update.posterior:.4f}{RESET} │ "
        f"Edge={color_edge(update.edge)} │ "
        f"z={update.z_score:+.2f}σ │ "
        f"Signal={color_signal(update.signal_strength, update.signal_direction)} │ "
        f"Kelly={update.kelly_fraction:.3f}"
    )

def print_order_fired(update: BayesianUpdate, pnl: float = None):
    direction_str = f"{GREEN}▲ LONG{RESET}" if update.edge_direction == "LONG" else f"{RED}▼ SHORT{RESET}"
    pnl_str = f" │ P&L={GREEN}{pnl:+.2f}{RESET}" if pnl and pnl > 0 else f" │ P&L={RED}{pnl:+.2f}{RESET}" if pnl else ""
    print(f"\n  {BOLD}🔔 ORDEN EJECUTADA{RESET} │ {direction_str} │ posterior={update.posterior:.4f} │ Kelly={update.kelly_fraction:.3f}{pnl_str}\n")

def print_stats(stats: dict, tick_n: int):
    roi_color = GREEN if stats['roi_%'] >= 0 else RED
    print(f"""
{BOLD}  ─── ESTADÍSTICAS (tick #{tick_n}) ──────────────────────────────{RESET}
  Bankroll  : ${stats['bankroll_actual']:.2f} USDC  (ROI: {roi_color}{stats['roi_%']:+.2f}%{RESET})
  Trades    : {stats['total_trades']} ejecutados | Win Rate: {stats['win_rate_%']:.1f}%
  P&L total : ${stats['pnl_total']:+.2f} USDC | Promedio: ${stats['pnl_promedio']:+.2f}
  Rechazadas: {stats['ordenes_rechazadas']} órdenes
  ─────────────────────────────────────────────────────────────
""")


# ─── Tasks asíncronos ─────────────────────────────────────────────────────────

async def data_ingestion_task(
    fetcher,
    state_queue: asyncio.Queue,
    config: dict,
    stop_event: asyncio.Event
):
    """
    Task 1: Escuchar
    Lee el estado del mercado continuamente y lo pone en la queue.
    """
    interval = config.get("tick_interval_seconds", 1.5)
    logger.info(f"data_ingestion_task iniciado — intervalo: {interval}s")

    while not stop_event.is_set():
        try:
            state = await fetcher.get_market_state()
            await state_queue.put(state)
        except Exception as e:
            logger.error(f"Error en ingesta de datos: {e}")
        await asyncio.sleep(interval)


async def inference_execution_task(
    engine: BayesianInference,
    executor,
    state_queue: asyncio.Queue,
    stats_queue: asyncio.Queue,
    config: dict,
    stop_event: asyncio.Event
):
    """
    Task 2: Calcular → Decidir → Ejecutar
    Consume estados, aplica Bayes, decide y ejecuta órdenes.
    """
    tick_n = 0
    max_ticks = config.get("max_ticks", None)

    logger.info("inference_execution_task iniciado")

    while not stop_event.is_set():
        try:
            # Esperar siguiente estado (timeout para poder revisar stop_event)
            try:
                state: MarketState = await asyncio.wait_for(
                    state_queue.get(), timeout=5.0
                )
            except asyncio.TimeoutError:
                continue

            tick_n += 1

            # ── Calcular posterior bayesiano ───────────────────────────────
            update: BayesianUpdate = engine.update(state)

            # ── Mostrar tick ───────────────────────────────────────────────
            print_tick(tick_n, state, update)

            # ── Decidir y ejecutar ─────────────────────────────────────────
            if update.edge_direction != "NONE":
                order = await executor.create_order(
                    update=update,
                    market_id=state.tick.market_id,
                    spread=state.tick.spread,
                )
                if order and order.pnl is not None:
                    print_order_fired(update, order.pnl)
                    await stats_queue.put(executor.get_stats())

            # ── Señal de consenso cada 10 ticks ───────────────────────────
            if tick_n % 10 == 0:
                consensus = engine.get_consensus_signal(n=5)
                if consensus:
                    logger.info(f"Señal de consenso (últimos 5): {consensus}")

            # ── Condición de parada ────────────────────────────────────────
            if max_ticks and tick_n >= max_ticks:
                logger.info(f"Alcanzado límite de {max_ticks} ticks. Deteniendo.")
                stop_event.set()

        except Exception as e:
            logger.error(f"Error en ciclo de inferencia: {e}", exc_info=True)


async def stats_reporter_task(
    executor,
    stats_queue: asyncio.Queue,
    config: dict,
    stop_event: asyncio.Event
):
    """
    Task 3: Imprimir estadísticas periódicas.
    """
    report_interval = config.get("stats_report_interval_ticks", 20)
    tick_n = 0

    while not stop_event.is_set():
        try:
            await asyncio.wait_for(stats_queue.get(), timeout=10.0)
            tick_n += 1
            if tick_n % report_interval == 0:
                stats = executor.get_stats()
                print_stats(stats, tick_n)
        except asyncio.TimeoutError:
            pass
        except Exception as e:
            logger.error(f"Error en stats reporter: {e}")


# ─── Bucle principal ──────────────────────────────────────────────────────────

async def run_bot():
    """
    Orquesta todos los tasks asíncronos del bot.
    """
    print_header()

    # Inicializar componentes
    fetcher  = create_data_fetcher(BOT_CONFIG)
    engine   = BayesianInference(BOT_CONFIG)
    executor = create_executor(BOT_CONFIG)

    # Queues de comunicación entre tasks
    state_queue = asyncio.Queue(maxsize=10)
    stats_queue = asyncio.Queue(maxsize=50)

    # Evento de parada coordinada
    stop_event = asyncio.Event()

    logger.info("Iniciando bot — Ctrl+C para detener")

    try:
        await asyncio.gather(
            data_ingestion_task(fetcher, state_queue, BOT_CONFIG, stop_event),
            inference_execution_task(engine, executor, state_queue, stats_queue, BOT_CONFIG, stop_event),
            stats_reporter_task(executor, stats_queue, BOT_CONFIG, stop_event),
        )
    except asyncio.CancelledError:
        pass
    finally:
        # Reporte final
        stats = executor.get_stats()
        print(f"\n{BOLD}{CYAN}═══ REPORTE FINAL ═══{RESET}")
        print_stats(stats, -1)
        logger.info("Bot detenido limpiamente.")


def main():
    try:
        asyncio.run(run_bot())
    except KeyboardInterrupt:
        print(f"\n{YELLOW}Bot detenido por el usuario (Ctrl+C){RESET}")


if __name__ == "__main__":
    main()
