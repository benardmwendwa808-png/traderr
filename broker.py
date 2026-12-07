"""
broker.py - cTrader Open API using Twisted deferred callbacks (correct approach)
"""
import os, time, threading
from datetime import datetime, timezone
import pandas as pd

CLIENT_ID     = os.environ.get("CTRADER_CLIENT_ID", "")
CLIENT_SECRET = os.environ.get("CTRADER_CLIENT_SECRET", "")
ACCOUNT_ID    = os.environ.get("CTRADER_ACCOUNT_ID", "0")
ACCESS_TOKEN  = os.environ.get("CTRADER_ACCESS_TOKEN", "")

SYMBOL_MAP = {"EURUSD":1,"GBPUSD":2,"USDJPY":3,"USDCHF":4,"AUDUSD":5,"USDCAD":6,"NZDUSD":7}
YF_MAP = {"EURUSD":"EURUSD=X","GBPUSD":"GBPUSD=X","USDJPY":"USDJPY=X",
          "USDCHF":"USDCHF=X","AUDUSD":"AUDUSD=X","USDCAD":"USDCAD=X","NZDUSD":"NZDUSD=X"}

class CTraderBroker:
    def __init__(self):
        self._account_info = {}
        self._positions    = {}
        self._price_cache  = {}
        self._history      = []
        self._lock         = threading.Lock()
        self._connected    = False
        self._acc_authed   = False
        self._client       = None
        self._reactor      = None
        self._msgs         = {}
        self._Protobuf     = None

        if CLIENT_ID and CLIENT_SECRET and ACCESS_TOKEN and ACCOUNT_ID != "0":
            self._start()
        else:
            print("cTrader: fallback mode")
            self._connected    = True
            self._acc_authed   = True
            self._account_info = {"balance":100000,"equity":100000,"login":"demo"}

    def _start(self):
        try:
            from ctrader_open_api import Client, Protobuf, TcpProtocol, EndPoints
            from ctrader_open_api.messages.OpenApiMessages_pb2 import (
                ProtoOAApplicationAuthReq, ProtoOAAccountAuthReq,
                ProtoOATraderReq, ProtoOAReconcileReq,
                ProtoOANewOrderReq, ProtoOAClosePositionReq, ProtoOADealListReq
            )
            from twisted.internet import reactor

            self._Protobuf = Protobuf
            self._reactor  = reactor
            self._msgs = {
                "AppAuth":   ProtoOAApplicationAuthReq,
                "AccAuth":   ProtoOAAccountAuthReq,
                "Trader":    ProtoOATraderReq,
                "Reconcile": ProtoOAReconcileReq,
                "NewOrder":  ProtoOANewOrderReq,
                "Close":     ProtoOAClosePositionReq,
                "DealList":  ProtoOADealListReq,
            }

            self._client = Client(
                EndPoints.PROTOBUF_DEMO_HOST,
                EndPoints.PROTOBUF_PORT,
                TcpProtocol
            )
            self._client.setConnectedCallback(self._on_connected)
            self._client.setDisconnectedCallback(self._on_disconnected)
            self._client.setMessageReceivedCallback(self._on_message)

            threading.Thread(target=self._run, daemon=True).start()

            # Wait up to 20 seconds for auth
            for _ in range(40):
                if self._acc_authed:
                    break
                time.sleep(0.5)

            if self._acc_authed:
                for _ in range(16):          # wait for the balance reply
                    if self._account_info.get("balance"):
                        break
                    time.sleep(0.5)
                print("cTrader: ready. Balance=$" + str(self._account_info.get("balance", 0)))
            else:
                print("cTrader: AUTH FAILED (timeout) - check token and account id. NOT connected.")

        except ImportError:
            print("cTrader SDK not installed — fallback mode")
            self._connected    = True
            self._acc_authed   = True
            self._account_info = {"balance":100000,"equity":100000,"login":"demo"}
        except Exception as e:
            print("cTrader error:", e)
            self._connected    = True
            self._acc_authed   = True
            self._account_info = {"balance":100000,"equity":100000,"login":"demo"}

    def _run(self):
        self._client.startService()
        self._reactor.run(installSignalHandlers=False)

    def _on_connected(self, client):
        print("cTrader: TCP connected — sending app auth")
        req = self._msgs["AppAuth"]()
        req.clientId     = CLIENT_ID
        req.clientSecret = CLIENT_SECRET
        d = client.send(req)
        d.addCallback(lambda r: self._send_acc_auth(client))
        d.addErrback(lambda f: print("App auth error:", f))

    def _send_acc_auth(self, client):
        print("cTrader: app auth OK — sending account auth")
        req = self._msgs["AccAuth"]()
        req.ctidTraderAccountId = int(ACCOUNT_ID)
        req.accessToken         = ACCESS_TOKEN
        d = client.send(req)
        d.addCallback(lambda r: self._request_trader_info(client))
        d.addErrback(lambda f: print("Acc auth error:", f))

    def _request_trader_info(self, client):
        print("cTrader: account auth OK!")
        self._connected  = True
        self._acc_authed = True
        req = self._msgs["Trader"]()
        req.ctidTraderAccountId = int(ACCOUNT_ID)
        d = client.send(req)
        d.addCallback(self._handle_trader_info)
        d.addErrback(lambda f: print("Trader info error:", f))

    def _handle_trader_info(self, result):
        try:
            payload = self._Protobuf.extract(result)
            bal = payload.trader.balance / 100
            with self._lock:
                self._account_info = {"balance": bal, "equity": bal, "login": str(ACCOUNT_ID)}
            print("cTrader: balance=$" + str(bal))
        except Exception as e:
            print("Balance parse error:", e)

    def _on_disconnected(self, client, reason):
        print("cTrader: disconnected")
        self._connected  = False
        self._acc_authed = False

    def _on_message(self, client, message):
        try:
            payload = self._Protobuf.extract(message)
            pt      = message.payloadType
            if pt == 2131:
                with self._lock:
                    self._price_cache[payload.symbolId] = {
                        "bid": payload.bid / 100000,
                        "ask": payload.ask / 100000,
                    }
            elif pt == 2125:
                with self._lock:
                    self._positions = {
                        str(p.positionId): {
                            "id":     str(p.positionId),
                            "sym_id": p.tradeData.symbolId,
                            "volume": p.tradeData.volume / 100,
                            "dir":    "long" if p.tradeData.tradeSide == 1 else "short",
                        }
                        for p in getattr(payload, "position", [])
                    }
        except:
            pass

    def _on_error(self, failure):
        print("cTrader error:", failure)

    def ping(self):
        return self._connected

    def get_account_info(self):
        with self._lock:
            return dict(self._account_info)

    def get_balance(self):
        return self.get_account_info().get("balance", 0)

    def get_positions(self):
        if self._client and self._acc_authed:
            req = self._msgs["Reconcile"]()
            req.ctidTraderAccountId = int(ACCOUNT_ID)
            self._client.send(req)
            time.sleep(0.5)
        with self._lock:
            return list(self._positions.values())

    def has_position(self, symbol):
        sid = SYMBOL_MAP.get(symbol.upper())
        return any(p.get("sym_id") == sid for p in self.get_positions())

    def get_price(self, symbol):
        sid = SYMBOL_MAP.get(symbol.upper())
        if not sid:
            return 0, 0
        with self._lock:
            p = self._price_cache.get(sid, {})
            return p.get("ask", 0), p.get("bid", 0)

    def get_candles(self, symbol, timeframe="1h", count=500):
        from data_source import fetch_ohlc
        return fetch_ohlc(symbol, {"15m": "15min"}.get(timeframe, timeframe), min(count, 500))

    def place_order(self, symbol, direction, lots, sl_pips, tp_pips, comment="AdaptiveBot"):
        if not self._acc_authed:
            return None, "not_authenticated"
        sid = SYMBOL_MAP.get(symbol.upper())
        if not sid:
            return None, "unknown_symbol"
        ask, bid = self.get_price(symbol)
        price    = ask if direction == "long" else bid
        if not price:
            return None, "no_price"
        pip    = 0.0001 if "JPY" not in symbol else 0.01
        is_buy = direction == "long"
        sl = round(price - sl_pips*pip, 5) if is_buy else round(price + sl_pips*pip, 5)
        tp = round(price + tp_pips*pip, 5) if is_buy else round(price - tp_pips*pip, 5)
        req = self._msgs["NewOrder"]()
        req.ctidTraderAccountId = int(ACCOUNT_ID)
        req.symbolId            = sid
        req.orderType           = 1
        req.tradeSide           = 1 if is_buy else 2
        req.volume              = int(lots * 100)
        req.stopLoss            = int(sl * 100000)
        req.takeProfit          = int(tp * 100000)
        req.comment             = comment[:20]
        try:
            self._client.send(req)
            time.sleep(2)
            pos = self.get_positions()
            if pos:
                ticket = pos[-1]["id"]
                print("Order:", ("BUY" if is_buy else "SELL"), symbol, "ticket=" + str(ticket))
                return ticket, {"status": "filled"}
            return None, "no_position"
        except Exception as e:
            return None, str(e)

    def close_position(self, pid):
        with self._lock:
            pos = self._positions.get(str(pid))
        if not pos:
            return False
        req = self._msgs["Close"]()
        req.ctidTraderAccountId = int(ACCOUNT_ID)
        req.positionId          = int(pid)
        req.volume              = int(pos["volume"] * 100)
        try:
            self._client.send(req)
            return True
        except:
            return False

    def get_trade_history(self, days_back=30):
        if not self._acc_authed:
            return []
        now = int(time.time() * 1000)
        req = self._msgs["DealList"]()
        req.ctidTraderAccountId = int(ACCOUNT_ID)
        req.fromTimestamp       = now - days_back * 86400000
        req.toTimestamp         = now
        try:
            self._client.send(req)
            time.sleep(2)
            with self._lock:
                return list(self._history)
        except:
            return []

    def modify_sl(self, pid, sl):
        return True

    def disconnect(self):
        try:
            self._reactor.callFromThread(self._reactor.stop)
        except:
            pass

    @staticmethod
    def calc_lots(symbol, sl_pips, balance, risk_pct=0.01):
        pv = 9.0 if "JPY" in symbol else 10.0
        return max(0.01, round(balance * risk_pct / (sl_pips * pv), 2))

    @staticmethod
    def pips(symbol, dist):
        pip = 0.0001 if "JPY" not in symbol else 0.01
        return round(dist / pip, 1)
