"""BIST taraması: her akşam aday hisseleri puanlar ve site/index.html üretir."""
import html
import json
import os
import re
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from datetime import datetime
from email.utils import parsedate_to_datetime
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


OLUMLU = r"\b(rekor|sözleşme|ihale|anlaşma|temettü|bedelsiz|geri alım|sipariş|yatırım teşviki|kâr artışı|kârını artır|tavan)"
OLUMSUZ = r"\b(zarar(?!-)|ceza|soruşturma|iptal|tedbir|bedelli|iflas|konkordato|taban|sert düşüş|hisse satışı|devre kesici)"


def etiket(baslik):
    b = baslik.replace("İ", "i").replace("I", "ı").lower()
    iyi, kotu = bool(re.search(OLUMLU, b)), bool(re.search(OLUMSUZ, b))
    if iyi == kotu:
        return "⚪"
    return "🟢" if iyi else "🔴"


def haberler(kod):
    """Son 7 günün en yeni 4 başlığı. Alınamazsa None döner."""
    adres = "https://news.google.com/rss/search?" + urllib.parse.urlencode(
        {"q": f"{kod} hisse when:7d", "hl": "tr", "gl": "TR", "ceid": "TR:tr"})
    try:
        istek = urllib.request.Request(adres, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(istek, timeout=20) as cevap:
            kok = ET.fromstring(cevap.read())
        ogeler = sorted(kok.iter("item"), reverse=True,
                        key=lambda o: parsedate_to_datetime(o.findtext("pubDate")))[:4]
        return [(o.findtext("title"), o.findtext("link"),
                 f"{parsedate_to_datetime(o.findtext('pubDate')):%d.%m}") for o in ogeler]
    except Exception as hata:
        print(f"Haber alınamadı ({kod}): {hata}")
        return None


def kart(sira, a):
    if a["haber"] is None:
        liste = "<li>Haberler alınamadı.</li>"
    else:
        liste = "".join(
            f"<li>{etiket(b)} <a href='{html.escape(l)}'>{html.escape(b)}</a> <small>{t}</small></li>"
            for b, l, t in a["haber"]) or "<li>Son 7 günde haber bulunamadı.</li>"
    durum = "Koşulu sağlıyor" if a["puan"] >= MIN_PUAN else "Zayıf aday"
    nedenler = "".join(f"<span>{html.escape(n)}</span>" for n in a["nedenler"]) or "<span>Kural yok</span>"
    return (f"<div class=k><h2>{sira}. {html.escape(a['kod'])} <small>{a['puan']}/4 · {durum}</small></h2>"
            f"<p><b>{a['kapanis']:.2f} TL</b> ({a['gun']}) · Zarar-kes {a['stop']:.2f} TL</p>"
            f"<p class=n>{nedenler}</p><ul>{liste}</ul></div>")


def sayfa(adaylar, sinyal, hepsi, tarih, taranan):
    def ozet(x):
        if len(x) == 0:
            return "veri yok"
        return f"{len(x)} işlem, kazanan %{(x > 0).mean() * 100:.0f}, işlem başı ortalama %{x.mean() * 100:+.2f}"

    if len(sinyal) and sinyal.mean() > 0:
        uyari = "Kural geçmişte maliyet sonrası artıda. Bu, gelecekte de öyle olacağını göstermez."
    else:
        uyari = "DİKKAT: Kural geçmişte maliyet sonrası kazandırmadı. Bu listeye göre para yatırmayın."

    satirlar = "".join(kart(i, a) for i, a in enumerate(adaylar, 1)) or "<p>Gösterilecek hisse yok.</p>"

    return f"""<!doctype html><html lang=tr><meta charset=utf-8>
<meta name=viewport content="width=device-width,initial-scale=1"><title>BIST Tarama</title>
<style>body{{font-family:system-ui;max-width:640px;margin:auto;padding:16px;background:#0f1419;color:#e7e9ea}}
a{{color:#6cb6ff;text-decoration:none}}
.k{{background:#1c232b;border-radius:14px;padding:2px 16px 6px;margin:14px 0}}
.n span{{display:inline-block;background:#2d3a47;border-radius:99px;padding:3px 10px;margin:2px;font-size:13px}}
ul{{padding:0;list-style:none}}li{{margin:8px 0;font-size:14px}}
.u{{background:#fff3cd;color:#000;padding:12px;border-radius:10px}}</style>
<h1>BIST Tarama</h1><p>Veri günü: {tarih} · Taranan: {taranan} hisse</p>
<p class=u>{uyari}<br><br>Kural: {ozet(sinyal)}<br>Kıyas (tüm likit hisseler): {ozet(hepsi)}</p>
<p>İzleme listesi (al emri değil). Haber işaretleri: 🟢 olumlu, 🔴 olumsuz, ⚪ belirsiz. Otomatik kelime eşleştirmesidir, yanılabilir; puana dahil değildir.</p>
{satirlar}
<p><small>Yatırım tavsiyesi değildir. Veriler ücretsiz kaynaklardan gelir, hatalı veya eksik olabilir.
Test yalnızca bugün işlem gören hisseleri kapsadığı için sonuçlar olduğundan iyi görünebilir.</small></p></html>"""


def main():
    kodlar = hisse_listesi()
    veriler = dict(fiyatlar(kodlar))
    if len(veriler) < len(kodlar) * 0.5:
        raise SystemExit(f"Verinin çoğu inmedi ({len(veriler)}/{len(kodlar)}). Daha sonra tekrar çalıştırın.")
    # Kaynak bazen birkaç hisseye fazladan gün ekliyor; çoğunluğun son gününü esas al.
    gunler = pd.Series([d.index[-1] for d in veriler.values()])
    son_gun = gunler.mode().max()
    print("Son veri günü dağılımı:", gunler.value_counts().head().to_dict())
    adaylar, sinyaller, tumu = [], [], []
    for kod, d in veriler.items():
        s, kurallar = hesapla(d)
        a, b = gecmis_test(d, s)
        sinyaller.append(a)
        tumu.append(b)
        son = s.iloc[-1]
        if d.index[-1] >= son_gun and son["likit"]:
            adaylar.append(dict(kod=kod, puan=int(son["puan"]), kapanis=son["kapanis"], gun=f"{d.index[-1]:%d.%m}",
                                stop=son["stop"], hacim=son["hacim"],
                                nedenler=[n for n, var in kurallar.iloc[-1].items() if var]))
    adaylar.sort(key=lambda x: (x["puan"], x["hacim"]), reverse=True)
    toplam = sum(a["puan"] >= MIN_PUAN for a in adaylar)
    secilen = adaylar[:10]
    for a in secilen:
        a["haber"] = haberler(a["kod"])
    tarih = f"{son_gun:%d.%m.%Y} (güncellendi {datetime.now(ZoneInfo('Europe/Istanbul')):%d.%m %H:%M})"
    os.makedirs("site", exist_ok=True)
    with open("site/index.html", "w", encoding="utf-8") as f:
        f.write(sayfa(secilen, pd.concat(sinyaller), pd.concat(tumu), tarih, len(veriler)))
    print(f"Tamam: {len(veriler)} hisse, {toplam} hisse koşulu sağlıyor")


if __name__ == "__main__":
    main()
