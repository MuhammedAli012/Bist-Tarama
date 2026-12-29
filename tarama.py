"""BIST taraması: her akşam aday hisseleri puanlar ve site/index.html üretir."""
import html
import json
import os
import urllib.request
from datetime import datetime
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import yfinance as yf

MALIYET = 0.004        # al + sat toplam komisyon ve fiyat kayması (%0,4 varsayım)
MIN_CIRO = 50_000_000  # 20 günlük ortanca günlük işlem hacmi (TL)
MIN_PUAN = 3           # 4 kuraldan en az kaçı sağlanmalı


def hisse_listesi():
    istek = urllib.request.Request(
        "https://scanner.tradingview.com/turkey/scan",
        data=json.dumps({"columns": ["name", "type"], "range": [0, 2000]}).encode(),
        headers={"Content-Type": "application/json", "User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(istek, timeout=30) as cevap:
        satirlar = json.load(cevap)["data"]
    return sorted({x["d"][0] for x in satirlar if x["d"][1] == "stock"})


def fiyatlar(kodlar):
    for i in range(0, len(kodlar), 100):
        parca = [k + ".IS" for k in kodlar[i:i + 100]]
        veri = yf.download(parca, period="3y", auto_adjust=True,
                           group_by="ticker", progress=False, threads=True)
        for s in parca:
            if s in veri.columns.get_level_values(0):
                d = veri[s].dropna()
                if len(d) > 80:
                    yield s[:-3], d


def hesapla(d):
    c, h, l, v = d["Close"], d["High"], d["Low"], d["Volume"]
    o20, o50 = c.rolling(20).mean(), c.rolling(50).mean()
    fark = c.diff()
    art = fark.clip(lower=0).ewm(alpha=1 / 14, adjust=False).mean()
    az = (-fark.clip(upper=0)).ewm(alpha=1 / 14, adjust=False).mean()
    rsi = 100 - 100 / (1 + art / az)
    tr = pd.concat([h - l, (h - c.shift()).abs(), (l - c.shift()).abs()], axis=1).max(axis=1)
    atr = tr.rolling(14).mean()
    hacim = v / v.shift().rolling(20).mean()
    kurallar = pd.DataFrame({
        "Yükselen trend": (c > o20) & (o20 > o50),
        "Hacim artışı": hacim > 1.5,
        "RSI 50-70": rsi.between(50, 70),
        "20 günün zirvesi aşıldı": c > h.shift().rolling(20).max(),
    })
    sonuc = pd.DataFrame(index=d.index)
    sonuc["puan"] = kurallar.sum(axis=1)
    sonuc["kapanis"] = c
    sonuc["stop"] = c - 1.5 * atr
    sonuc["hacim"] = hacim
    sonuc["likit"] = (c * v).rolling(20).median() >= MIN_CIRO
    return sonuc, kurallar


def gecmis_test(d, s):
    """Sinyalden sonraki gün açılışta al, aynı gün kapanışta (ya da stopta) sat."""
    acilis, dusuk, kapanis = d["Open"].shift(-1), d["Low"].shift(-1), d["Close"].shift(-1)
    alinabilir = (acilis < d["Close"] * 1.095) & (acilis > s["stop"]) & s["likit"]
    cikis = pd.Series(np.where(dusuk <= s["stop"], s["stop"], kapanis), index=d.index)
    getiri = cikis / acilis - 1 - MALIYET
    return getiri[alinabilir & (s["puan"] >= MIN_PUAN)].dropna(), getiri[alinabilir].dropna()


def sayfa(adaylar, sinyal, hepsi, tarih, taranan):
    def ozet(x):
        if len(x) == 0:
            return "veri yok"
        return f"{len(x)} işlem, kazanan %{(x > 0).mean() * 100:.0f}, işlem başı ortalama %{x.mean() * 100:+.2f}"

    if len(sinyal) and sinyal.mean() > 0:
        uyari = "Kural geçmişte maliyet sonrası artıda. Bu, gelecekte de öyle olacağını göstermez."
    else:
        uyari = "DİKKAT: Kural geçmişte maliyet sonrası kazandırmadı. Bu listeye göre para yatırmayın."

    satirlar = "".join(
        f"<div class=k><h2>{html.escape(a['kod'])} <small>{a['puan']}/4</small></h2>"
        f"<p>Kapanış {a['kapanis']:.2f} TL · Zarar-kes {a['stop']:.2f} TL</p>"
        f"<p>{html.escape(', '.join(a['nedenler']))}</p>"
        f"<a href='https://news.google.com/search?q={a['kod']}+hisse&hl=tr&gl=TR&ceid=TR:tr'>Haberleri oku</a></div>"
        for a in adaylar) or "<p>Bugün koşulları sağlayan hisse yok.</p>"

    return f"""<!doctype html><html lang=tr><meta charset=utf-8>
<meta name=viewport content="width=device-width,initial-scale=1"><title>BIST Tarama</title>
<style>body{{font-family:system-ui;max-width:640px;margin:auto;padding:16px}}
.k{{border:1px solid #ccc;border-radius:10px;padding:0 14px 12px;margin:10px 0}}
.u{{background:#fff3cd;color:#000;padding:12px;border-radius:8px}}</style>
<h1>BIST Tarama</h1><p>Veri günü: {tarih} · Taranan: {taranan} hisse</p>
<p class=u>{uyari}<br><br>Kural: {ozet(sinyal)}<br>Kıyas (tüm likit hisseler): {ozet(hepsi)}</p>
{satirlar}
<p><small>Yatırım tavsiyesi değildir. Veriler ücretsiz kaynaklardan gelir, hatalı veya eksik olabilir.
Test yalnızca bugün işlem gören hisseleri kapsadığı için sonuçlar olduğundan iyi görünebilir.</small></p></html>"""


def main():
    kodlar = hisse_listesi()
    veriler = dict(fiyatlar(kodlar))
    if len(veriler) < len(kodlar) * 0.5:
        raise SystemExit(f"Verinin çoğu inmedi ({len(veriler)}/{len(kodlar)}). Daha sonra tekrar çalıştırın.")
    son_gun = max(d.index[-1] for d in veriler.values())
    adaylar, sinyaller, tumu = [], [], []
    for kod, d in veriler.items():
        s, kurallar = hesapla(d)
        a, b = gecmis_test(d, s)
        sinyaller.append(a)
        tumu.append(b)
        son = s.iloc[-1]
        if d.index[-1] == son_gun and son["likit"] and son["puan"] >= MIN_PUAN:
            adaylar.append(dict(kod=kod, puan=int(son["puan"]), kapanis=son["kapanis"],
                                stop=son["stop"], hacim=son["hacim"],
                                nedenler=[n for n, var in kurallar.iloc[-1].items() if var]))
    adaylar.sort(key=lambda x: (x["puan"], x["hacim"]), reverse=True)
    tarih = f"{son_gun:%d.%m.%Y} (güncellendi {datetime.now(ZoneInfo('Europe/Istanbul')):%d.%m %H:%M})"
    os.makedirs("site", exist_ok=True)
    with open("site/index.html", "w", encoding="utf-8") as f:
        f.write(sayfa(adaylar[:10], pd.concat(sinyaller), pd.concat(tumu), tarih, len(veriler)))
    print(f"Tamam: {len(veriler)} hisse, {len(adaylar)} aday")


if __name__ == "__main__":
    main()
