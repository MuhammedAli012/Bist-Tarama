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


def son_seans():
    """TradingView'den her hissenin son seans değerleri."""
    sutunlar = ["name", "open", "high", "low", "close", "volume"]
    istek = urllib.request.Request(
        "https://scanner.tradingview.com/turkey/scan",
        data=json.dumps({"columns": sutunlar, "range": [0, 2000]}).encode(),
        headers={"Content-Type": "application/json", "User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(istek, timeout=30) as cevap:
        satirlar = json.load(cevap)["data"]
    return {x["d"][0]: x["d"][1:] for x in satirlar if None not in x["d"]}


def tamamla(veriler, seans):
    """Kaynak son günü yalnızca bazı hisselerde verdiyse eksikleri doldurur."""
    en_yeni = max(d.index[-1] for d in veriler.values())
    sayi = 0
    for kod, d in veriler.items():
        if d.index[-1] >= en_yeni or kod not in seans:
            continue
        o, h, l, c, v = seans[kod]
        eski = d.iloc[-1]
        if abs(c - eski["Close"]) < 0.005 and v == eski["Volume"]:
            continue  # yeni bilgi yok
        if not 0.75 < c / eski["Close"] < 1.25:
            continue  # bölünme veya hatalı veri olabilir
        yeni = pd.DataFrame([dict(Open=o, High=h, Low=l, Close=c, Volume=v)], index=[en_yeni])
        veriler[kod] = pd.concat([d, yeni])
        sayi += 1
    print(f"{en_yeni:%d.%m} günü {sayi} hissede TradingView'den tamamlandı")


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
OLUMSUZ = r"\b(zarar(?!-)|ceza|soruşturma|iptal|tedbir|bedelli|iflas|konkordato|taban|sert düşüş|hisse satışı|devre kesici|yasağ|yasak|kısıtlama|brüt takas)"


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
        ilgili = [o for o in kok.iter("item")
                  if re.search(rf"\b{kod}\b", o.findtext("title") or "")]
        ogeler = sorted(ilgili, reverse=True,
                        key=lambda o: parsedate_to_datetime(o.findtext("pubDate")))[:4]
        return [(o.findtext("title"), o.findtext("link"),
                 f"{parsedate_to_datetime(o.findtext('pubDate')):%d.%m}") for o in ogeler]
    except Exception as hata:
        print(f"Haber alınamadı ({kod}): {hata}")
        return None


def grafik(d):
    """Son 60 günün fiyatı, ortalamaları, destek ve direnci (SVG)."""
    c = d["Close"]
    seriler = [(c, "#e7e9ea", 2), (c.rolling(20).mean(), "#f5a623", 1.3),
               (c.rolling(50).mean(), "#4aa8ff", 1.3)]
    seriler = [(x.iloc[-60:].to_numpy(), renk, kalin) for x, renk, kalin in seriler]
    destek, direnc = d["Low"].iloc[-21:-1].min(), d["High"].iloc[-21:-1].max()
    tum = np.concatenate([x for x, _, _ in seriler] + [[destek, direnc]])
    alt, ust = np.nanmin(tum), np.nanmax(tum)
    n = len(seriler[0][0])

    def y(v):
        return 150 - (v - alt) / ((ust - alt) or 1) * 140

    ic = "".join(
        f"<line x1=0 x2=300 y1={y(v):.1f} y2={y(v):.1f} stroke='{renk}' stroke-dasharray='4 4'/>"
        for v, renk in ((direnc, "#ff6b6b"), (destek, "#3ddc84")))
    for x, renk, kalin in seriler:
        noktalar = " ".join(f"{i * 300 / (n - 1):.1f},{y(v):.1f}" for i, v in enumerate(x) if not np.isnan(v))
        ic += f"<polyline points='{noktalar}' fill=none stroke='{renk}' stroke-width={kalin} />"
    return (f"<svg viewBox='0 0 300 160' width=100%>{ic}</svg>"
            "<p><small>Beyaz: fiyat · Turuncu: 20 gün ort. · Mavi: 50 gün ort. · "
            "Kesikli kırmızı: direnç · Kesikli yeşil: destek</small></p>")


def yorum(d):
    c = d["Close"]
    son = c.iloc[-1]
    o20, o50 = c.rolling(20).mean().iloc[-1], c.rolling(50).mean().iloc[-1]
    destek, direnc = d["Low"].iloc[-21:-1].min(), d["High"].iloc[-21:-1].max()
    fark = c.diff()
    art = fark.clip(lower=0).ewm(alpha=1 / 14, adjust=False).mean().iloc[-1]
    az = (-fark.clip(upper=0)).ewm(alpha=1 / 14, adjust=False).mean().iloc[-1]
    rsi = 100 * art / (art + az) if art + az else 50
    macd = c.ewm(span=12, adjust=False).mean() - c.ewm(span=26, adjust=False).mean()
    hacim = d["Volume"].iloc[-1] / d["Volume"].iloc[-21:-1].mean()
    cumleler = []
    if son > o20 > o50:
        cumleler.append("Trend yukarı: fiyat 20 günlük, o da 50 günlük ortalamanın üstünde.")
    elif son < o20 < o50:
        cumleler.append("Trend aşağı: fiyat ve kısa ortalama, uzun ortalamanın altında.")
    else:
        cumleler.append("Trend kararsız: fiyat ve ortalamalar net bir yön göstermiyor.")
    if rsi >= 70:
        cumleler.append(f"RSI {rsi:.0f}: çok yükselmiş, geri çekilme riski var.")
    elif rsi <= 30:
        cumleler.append(f"RSI {rsi:.0f}: çok satılmış, ama düşüş sürebilir.")
    else:
        cumleler.append(f"RSI {rsi:.0f}: {'alıcılar' if rsi >= 50 else 'satıcılar'} daha güçlü.")
    sinyal = macd.ewm(span=9, adjust=False).mean()
    cumleler.append("MACD: momentum " + ("yukarı yönlü." if macd.iloc[-1] > sinyal.iloc[-1] else "zayıflıyor."))
    cumleler.append(f"Hacim son 20 gün ortalamasının {hacim:.1f} katı.")
    if son > direnc:
        cumleler.append(f"{direnc:.2f} TL direnci aşıldı; altına dönerse kırılım başarısız sayılır.")
    else:
        cumleler.append(f"Direnç {direnc:.2f} TL (%{(direnc / son - 1) * 100:.1f} yukarıda).")
    if son < destek:
        cumleler.append(f"{destek:.2f} TL desteği kırıldı.")
    else:
        cumleler.append(f"Destek {destek:.2f} TL (%{(1 - destek / son) * 100:.1f} aşağıda).")
    return cumleler


def kart(sira, a):
    if a["haber"] is None:
        liste = "<li>Haberler alınamadı.</li>"
    else:
        liste = "".join(
            f"<li>{etiket(b)} <a href='{html.escape(l)}'>{html.escape(b)}</a> <small>{t}</small></li>"
            for b, l, t in a["haber"]) or "<li>Son 7 günde hisse kodunu içeren başlık bulunamadı.</li>"
    durum = "Koşulu sağlıyor" if a["puan"] >= MIN_PUAN else "Zayıf aday"
    nedenler = "".join(f"<span>{html.escape(n)}</span>" for n in a["nedenler"]) or "<span>Kural yok</span>"
    return (f"<div class=k><h2>{sira}. {html.escape(a['kod'])} <small>{a['puan']}/4 · {durum}</small></h2>"
            f"<p><b>{a['kapanis']:.2f} TL</b> ({a['gun']}) · Zarar-kes {a['stop']:.2f} TL</p>"
            f"<p class=n>{nedenler}</p>{grafik(a['d'])}"
            f"<h3>Grafik yorumu</h3><ul>{''.join(f'<li>{x}</li>' for x in yorum(a['d']))}</ul>"
            f"<h3>Haberler</h3><ul>{liste}</ul></div>")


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
    try:
        tamamla(veriler, son_seans())
    except Exception as hata:
        print(f"Son seans tamamlanamadı: {hata}")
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
            adaylar.append(dict(kod=kod, puan=int(son["puan"]), d=d, kapanis=son["kapanis"], gun=f"{d.index[-1]:%d.%m}",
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
