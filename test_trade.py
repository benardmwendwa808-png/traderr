"""
test_trade.py - places ONE smallest-size DEMO trade to prove the order path works, then closes it.

  python run_pc.py --testtrade             BTCUSD (crypto trades 24/7, so this works any time)
  python run_pc.py --testtrade ETHUSD      another symbol
  python run_pc.py --testtrade BTCUSD keep leave it open (it has its stop-loss and take-profit) - close it by hand in cTrader

Demo only (the PC blocks live accounts). Stop-loss 1% and take-profit 2% from the price, smallest size the broker allows.
"""
import os, sys, time


def run(symbol="BTCUSD", keep=False, broker=None, wait=45):
    import ctrader_json as CJ, crypto_scan as CS
    own = broker is None
    if own:
        broker = CJ.JsonBroker.from_env(state_dir=os.path.join("state_pc", "test")).connect()
    try:
        if not broker.info.get("live") is False:
            print("This is not a demo account - stopping.")
            return
        ids, missing = CS.crypto_symbol_ids(broker, [symbol])
        if symbol not in ids:
            print("%s is not offered by this account. Run: python run_pc.py --symbols" % symbol)
            return
        CS.load_details(broker, ids)
        d = broker.details[symbol]
        print("Demo account %s, balance %.2f" % (broker.info.get("login"), broker.info.get("balance", 0)))
        q = CS.read_spreads(broker, ids)
        if symbol not in q:
            print("No live price for %s right now (market closed?). Try again when it is open." % symbol)
            return
        bid, ask = q[symbol]
        mid = (bid + ask) / 2
        vol, lots, note = CJ.volume_for_lots(1e-9, d)
        units = lots * d["lotSize"] / 100.0
        print("Price %s (spread %s). Smallest size: volume %s = %g lots = %g units, worth about $%.2f%s" % (
            CS.fnum(mid), CS.fnum(ask - bid), vol, lots, units, units * mid, (" - " + note) if note else ""))
        broker.auto, broker.max_late_min, broker.max_lots = True, 60, 1e9
        broker.max_open, broker.max_per_day = 5, 8
        ps = CJ.pip_size(d, symbol)
        pid, info = broker.place_order(symbol, "long", lots, mid * 0.01 / ps, mid * 0.02 / ps, comment="ADF test")
        if not pid:
            print("\nTEST ORDER NOT PLACED: %s" % info)
            return
        print("\nORDER ACCEPTED: position %s, %g lots (relative stop %s, relative target %s)" % (pid, info["lots"], info["rel_sl"], info["rel_tp"]))
        time.sleep(2)
        mine = [p for p in broker.positions() if p["id"] == pid]
        if mine:
            p = mine[0]
            print("The broker shows: %s, volume %s, price %s, stop-loss %s, take-profit %s" % (p["side"], p["volume"], p["price"], p["stop_loss"], p["take_profit"]))
            if not p["stop_loss"] or not p["take_profit"]:
                print("WARNING: no stop-loss or take-profit recorded - do not trust auto-trading until this is fixed")
        else:
            print("WARNING: the new position is not in the broker's list")
        if keep:
            print("Left open on purpose. Close it by hand in cTrader (Trade tab -> the position -> close).")
            return
        print("Look at your cTrader app now - the position should be there. Closing it in %d seconds ..." % wait)
        time.sleep(wait)
        try:
            broker.close_position(pid, mine[0]["volume"] if mine else info["volume"])
            time.sleep(2)
            still = any(p["id"] == pid for p in broker.positions())
            print("Closed again: " + ("NO - still open, close it by hand in cTrader!" if still else "yes. The order path works end to end."))
        except Exception as e:
            print("CLOSE FAILED: %s - close it by hand in cTrader" % e)
        broker.forget_order(pid)
    finally:
        if own:
            broker.disconnect()
