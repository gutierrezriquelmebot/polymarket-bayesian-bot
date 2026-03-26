"""
config.py
─────────
Configuración centralizada del bot.
Modifica estos parámetros para ajustar el comportamiento.
"""

BOT_CONFIG = {

    # ── Modo de operación ─────────────────────────────────────────────────
    "simulation_mode": True,        # True = sin API keys | False = producción real

    # ── Mercado objetivo ──────────────────────────────────────────────────
    "market_id": "BTC-65k-DEC2025", # ID del mercado en Polymarket
    "symbol":    "BTCUSDT",         # Par en Binance para Order Flow

    # ── Parámetros bayesianos ─────────────────────────────────────────────
    "sigma_threshold":  2.0,        # σ mínimo para señal válida
    "strong_threshold": 3.0,        # σ para señal fuerte
    "initial_yes_price": 0.52,      # precio inicial simulado de la acción

    # ── Umbrales de ejecución ─────────────────────────────────────────────
    "long_threshold":  0.08,        # P(H|E) > prior + 0.08 → comprar
    "short_threshold": 0.12,        # P(H|E) < prior - 0.12 → vender

    # ── Kelly ─────────────────────────────────────────────────────────────
    "max_kelly_fraction": 0.25,     # máximo 25% del bankroll por trade
    "min_edge_to_execute": 0.05,    # edge mínimo absoluto

    # ── Gestión de riesgo ─────────────────────────────────────────────────
    "initial_bankroll_usdc": 1000.0,
    "min_order_usdc":        5.0,
    "max_order_usdc":        500.0,
    "max_spread":            0.05,  # rechazar si spread > 5%

    # ── Timing ────────────────────────────────────────────────────────────
    "tick_interval_seconds":        1.5,   # frecuencia de muestreo
    "stats_report_interval_ticks":  20,    # imprimir stats cada N órdenes
    "max_ticks":                    None,  # None = correr indefinidamente

    # ── Simulador ─────────────────────────────────────────────────────────
    "vol_delta_std": 150_000,       # desviación estándar del volume delta (USDC)

    # ── APIs (solo modo LIVE) ─────────────────────────────────────────────
    # Las credenciales se leen desde variables de entorno, NUNCA hardcodeadas:
    #   export POLYMARKET_API_KEY='tu-api-key'
    #   export POLYMARKET_PRIVATE_KEY='0x...'
    #   export POLYGON_RPC_URL='https://polygon-mainnet.g.alchemy.com/v2/...'
}
