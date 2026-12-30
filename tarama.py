"""BIST taraması: her akşam aday hisseleri puanlar ve site/index.html üretir."""
import html
import json
import os
import re
import struct
import zlib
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
MAKS_BOSLUK = 0.02     # açılış, kapanışın %2'sinden yukarıdaysa alınmaz
MAKS_OYNAKLIK = 0.07   # ortalama günlük aralık fiyatın %7'sini geçerse riskli
MAKS_YUKSELIS = 0.40   # 20 günde %40'tan fazla yükselen riskli
MAKS_RSI = 75
MIN_ODUL = 1.5         # hedefteki kazanç, stoptaki riskin en az bu kadar katı olmalı
MIN_PUAN = 3           # 4 kuraldan en az kaçı sağlanmalı
LISTE_SAYISI = 5       # günlük listede en fazla kaç hisse
GUCLU_PUAN = 4         # bu puandakilerin yanına yıldız konur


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


def seviyeler(c, h, l, atr):
    """Stop: son 10 günün desteğinin biraz altı. Hedef: fiyatın üstündeki en yakın direnç."""
    # Stop uzaklığı 1 ile 2,5 günlük hareket arasında tutulur
    stop = (l.rolling(10).min() - 0.3 * atr).clip(lower=c - 2.5 * atr, upper=c - atr)
    esik = c + atr  # bundan yakın tepe, hedef olarak anlamsız
    tepeler = [h.rolling(n, min_periods=10).max() for n in (20, 60, 120)]
    direnc = pd.concat([t.where(t > esik) for t in tepeler], axis=1).min(axis=1)
    # Üstte direnç yoksa 3 günlük hareket; 10 gün için en fazla 4
    hedef = direnc.fillna(c + 3 * atr).clip(upper=c + 4 * atr)
    return stop.where(atr.notna()), hedef.where(atr.notna())


def yontem_sonucu(d, s, stop, hedef):
    """Koşulu sağlayan sinyallerde 10 günde getiri ve hedef/stop gerçekleşmesi."""
    t = s.assign(stop=s[stop], hedef=s[hedef])
    getiri = vade_getirileri(d, t)[10]
    durum = pd.Series(0, index=d.index)
    for k in range(10, 0, -1):
        acilis = d["Open"].shift(-k)
        durum = durum.mask(d["High"].shift(-k) >= t["hedef"], 1)
        durum = durum.mask(d["Low"].shift(-k) <= t["stop"], -1)
        durum = durum.mask(acilis >= t["hedef"], 1)
    x = pd.DataFrame({"getiri": getiri, "durum": durum.reindex(getiri.index),
                      "odul": t["odul"].reindex(getiri.index)})
    return x[t["puan"].reindex(getiri.index) >= MIN_PUAN]


def yontem_tablosu(eski, yeni):
    satirlar = ""
    for ad, x in (("Eski (oynaklık)", eski), ("Destek/direnç", yeni),
                  ("Destek/direnç + eleme", yeni[yeni["odul"] >= MIN_ODUL])):
        if len(x) == 0:
            continue
        ort = x["getiri"].mean() * 100
        satirlar += (f"<tr><td>{ad}</td><td>%{(x['durum'] == 1).mean() * 100:.0f}</td>"
                     f"<td>%{(x['durum'] == -1).mean() * 100:.0f}</td>"
                     f"<td class={'art' if ort > 0 else 'eks'}>{ort:+.2f}</td><td>{len(x)}</td></tr>")
    return ("<div class=r><b>🎯 Hedef/stop yöntemi (10 gün)</b><table><tr><th>Yöntem</th><th>Hedefe ulaşan</th>"
            "<th>Stop olan</th><th>Ortalama %</th><th>İşlem</th></tr>" + satirlar + "</table><small>Geçmişte koşulu "
            "sağlayan sinyallerin sonucu, komisyon düşülmüş. Kalanlar 10. gün kapanışında satılmış sayılır.</small></div>")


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
    sonuc["eski_stop"], sonuc["eski_hedef"] = c - 1.5 * atr, c + 3 * atr  # karşılaştırma için
    sonuc["stop"], sonuc["hedef"] = seviyeler(c, h, l, atr)
    sonuc["odul"] = (sonuc["hedef"] - c) / (c - sonuc["stop"])
    sonuc["hacim"] = hacim
    sonuc["likit"] = (c * v).rolling(20).median() >= MIN_CIRO
    sonuc["oynaklik"] = atr / c
    sonuc["riskli"] = (sonuc["oynaklik"] > MAKS_OYNAKLIK) | (c / c.shift(20) - 1 > MAKS_YUKSELIS) | (rsi > MAKS_RSI)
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


RISK_HABERI = r"tedbir|brüt takas|yasağ|yasak|kısıtlama|konkordato|iflas|soruşturma"


def risk_haberi(kod):
    """Son 30 günde hisseyle ilgili tedbir vb. başlık var mı? Kontrol edilemezse None."""
    adres = "https://news.google.com/rss/search?" + urllib.parse.urlencode(
        {"q": f"{kod} tedbir when:30d", "hl": "tr", "gl": "TR", "ceid": "TR:tr"})
    try:
        istek = urllib.request.Request(adres, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(istek, timeout=20) as cevap:
            basliklar = [o.findtext("title") or "" for o in ET.fromstring(cevap.read()).iter("item")]
    except Exception as hata:
        print(f"Risk kontrolü yapılamadı ({kod}): {hata}")
        return None
    return any(re.search(rf"\b{kod}\b", b) and re.search(RISK_HABERI, b.replace("İ", "i").lower())
               for b in basliklar)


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
    """Son 60 günün mum grafiği, ortalamalar, destek/direnç ve hacim (SVG)."""
    c = d["Close"]
    son = d.iloc[-60:]
    o20 = c.rolling(20).mean().iloc[-60:].to_numpy()
    o50 = c.rolling(50).mean().iloc[-60:].to_numpy()
    destek, direnc = d["Low"].iloc[-21:-1].min(), d["High"].iloc[-21:-1].max()
    degerler = np.concatenate([son["Low"], son["High"], o20, o50])
    alt, ust = np.nanmin(degerler), np.nanmax(degerler)
    n = len(son)
    en, adim = 350, 350 / n

    def x(i):
        return i * adim + adim / 2

    def y(v):
        return 220 - (v - alt) / ((ust - alt) or 1) * 210

    ic = ""
    for i in range(4):  # yatay çizgiler ve fiyat ekseni
        v = alt + (ust - alt) * i / 3
        ic += (f"<line x1=0 x2={en} y1={y(v):.1f} y2={y(v):.1f} stroke='#263241'/>"
               f"<text x=398 y={y(v) + 3:.1f} text-anchor=end fill='#8b98a5' font-size=10>{v:.2f}</text>")
    for v, renk, ad in ((direnc, "#ffb020", "Direnç"), (destek, "#b58cff", "Destek")):
        ic += (f"<line x1=0 x2={en} y1={y(v):.1f} y2={y(v):.1f} stroke='{renk}' stroke-dasharray='5 4'/>"
               f"<text x=2 y={y(v) - 3:.1f} fill='{renk}' font-size=10>{ad} {v:.2f}</text>")
    azami = son["Volume"].max() or 1
    for i, (o, h, l, k, v) in enumerate(son[["Open", "High", "Low", "Close", "Volume"]].to_numpy()):
        renk = "#26c281" if k >= o else "#f0524f"
        ic += (f"<line x1={x(i):.1f} x2={x(i):.1f} y1={y(h):.1f} y2={y(l):.1f} stroke='{renk}'/>"
               f"<rect x={x(i) - adim * .35:.1f} y={y(max(o, k)):.1f} width={adim * .7:.1f} "
               f"height={max(y(min(o, k)) - y(max(o, k)), 1):.1f} fill='{renk}'/>"
               f"<rect x={x(i) - adim * .35:.1f} y={285 - v / azami * 45:.1f} width={adim * .7:.1f} "
               f"height={v / azami * 45:.1f} fill='{renk}' opacity=.5 />")
    for seri, renk in ((o20, "#f5d442"), (o50, "#4aa8ff")):
        noktalar = " ".join(f"{x(i):.1f},{y(v):.1f}" for i, v in enumerate(seri) if not np.isnan(v))
        ic += f"<polyline points='{noktalar}' fill=none stroke='{renk}' stroke-width=1.6 />"
    for i, hiza in ((0, "start"), (n // 2, "middle"), (n - 1, "end")):
        ic += (f"<text x={x(i):.1f} y=300 text-anchor={hiza} fill='#8b98a5' "
               f"font-size=10>{son.index[i]:%d.%m}</text>")
    ic += "<text x=0 y=237 fill='#8b98a5' font-size=10>Hacim</text>"
    return (f"<svg viewBox='0 0 400 305' width=100%>{ic}</svg>"
            "<p><small>Yeşil mum: gün yükselişle kapandı · Kırmızı: düşüşle · "
            "Sarı çizgi: 20 gün ort. · Mavi: 50 gün ort.</small></p>")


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


ACIKLAMA = {
    "Yükselen trend": ("Fiyat yukarı yönde mi?", "Fiyat 20 günlük, o da 50 günlük ortalamanın üstünde olmalı."),
    "Hacim artışı": ("Hisseye ilgi arttı mı?", "Günlük işlem, 20 günlük ortalamanın 1,5 katını geçmeli."),
    "RSI 50-70": ("Alıcılar güçlü mü, aşırıya kaçmadan?", "Güç göstergesi (RSI) 50 ile 70 arasında olmalı."),
    "20 günün zirvesi aşıldı": ("Yeni bir tepe yaptı mı?", "Kapanış, önceki 20 günün en yükseğini geçmeli."),
}


RASYOLAR = [  # (TradingView alanı, ad, açıklama)
    ("price_earnings_ttm", "F/K", "Fiyatın yıllık hisse başı kâra oranı. Eksi veya boşsa kâr yoktur."),
    ("price_book_fq", "PD/DD", "Piyasa değerinin özkaynağa oranı."),
    ("return_on_equity", "Özsermaye kârlılığı (%)", "Ortakların parasıyla ne kadar kâr edildiği."),
    ("net_margin", "Net kâr marjı (%)", "Satışın ne kadarı kâra dönüşüyor."),
    ("debt_to_equity", "Borç / Özkaynak", "Yükseldikçe borç yükü artar."),
    ("current_ratio", "Cari oran", "1'in altı kısa vadeli borç ödemede zorlanma işareti olabilir."),
]


def rasyolar():
    """Alan alan çeker; biri alınamazsa diğerleri etkilenmez."""
    sonuc = {}
    for alan, _, _ in RASYOLAR:
        try:
            istek = urllib.request.Request(
                "https://scanner.tradingview.com/turkey/scan",
                data=json.dumps({"columns": ["name", alan], "range": [0, 2000]}).encode(),
                headers={"Content-Type": "application/json", "User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(istek, timeout=30) as cevap:
                for x in json.load(cevap)["data"]:
                    sonuc.setdefault(x["d"][0], {})[alan] = x["d"][1]
        except Exception as hata:
            print(f"Rasyo alınamadı ({alan}): {hata}")
    return sonuc


def teknik(d):
    c, h, l = d["Close"], d["High"], d["Low"]
    son = c.iloc[-1]
    satir = []

    def ekle(ad, deger, aciklama):
        satir.append((ad, "—" if pd.isna(deger) else f"{deger:.1f}", aciklama))

    ekle("5 günlük değişim (%)", (son / c.iloc[-6] - 1) * 100, "Son bir haftalık hareket.")
    ekle("20 günlük değişim (%)", (son / c.iloc[-21] - 1) * 100, "Son bir aylık hareket.")
    o200 = c.rolling(200).mean().iloc[-1]
    ekle("200 gün ort. uzaklık (%)", (son / o200 - 1) * 100, "Artıysa uzun vadeli ortalamanın üstünde.")
    orta, sapma = c.rolling(20).mean().iloc[-1], c.rolling(20).std().iloc[-1]
    ekle("Bollinger konumu (%)", (son - (orta - 2 * sapma)) / (4 * sapma) * 100 if sapma else np.nan,
         "0 alt bant, 100 üst bant.")
    dip, tepe = l.iloc[-14:].min(), h.iloc[-14:].max()
    ekle("Stokastik", (son - dip) / (tepe - dip) * 100 if tepe > dip else np.nan,
         "80 üstü aşırı alım, 20 altı aşırı satım sayılır.")
    tr = pd.concat([h - l, (h - c.shift()).abs(), (l - c.shift()).abs()], axis=1).max(axis=1)
    atr = tr.ewm(alpha=1 / 14, adjust=False).mean()
    yukari, asagi = h.diff(), -l.diff()
    arti = yukari.where((yukari > asagi) & (yukari > 0), 0).ewm(alpha=1 / 14, adjust=False).mean() / atr
    eksi = asagi.where((asagi > yukari) & (asagi > 0), 0).ewm(alpha=1 / 14, adjust=False).mean() / atr
    adx = (100 * (arti - eksi).abs() / (arti + eksi)).ewm(alpha=1 / 14, adjust=False).mean()
    ekle("ADX (trend gücü)", adx.iloc[-1], "25 üstü güçlü trend; yönünü söylemez.")
    ekle("Günlük oynaklık (%)", atr.iloc[-1] / son * 100, "Ortalama günlük fiyat aralığı. Yüksekse risk yüksek.")
    return satir


def tablo(satirlar):
    return "<ul>" + "".join(
        f"<li class=o><span><b>{ad}</b><small>{ac}</small></span><b>{deger}</b></li>"
        for ad, deger, ac in satirlar) + "</ul>"


ARALIKLAR = {  # alan: (renk kuralı, açıklama)
    "price_earnings_ttm": (lambda v: "🔴" if v <= 0 else "🟢" if v <= 10 else "🟡" if v <= 20 else "🔴",
                           "🟢 0-10 ucuz · 🟡 10-20 orta · 🔴 20 üstü pahalı veya zarar"),
    "price_book_fq": (lambda v: "🔴" if v <= 0 or v > 3 else "🟢" if v <= 1.5 else "🟡",
                      "🟢 0-1,5 · 🟡 1,5-3 · 🔴 3 üstü veya eksi"),
    "return_on_equity": (lambda v: "🟢" if v >= 30 else "🟡" if v >= 15 else "🔴",
                         "🟢 30 üstü · 🟡 15-30 · 🔴 15 altı"),
    "net_margin": (lambda v: "🟢" if v >= 10 else "🟡" if v >= 0 else "🔴",
                   "🟢 10 üstü · 🟡 0-10 · 🔴 eksi (zarar)"),
    "debt_to_equity": (lambda v: "🔴" if v < 0 or v > 2 else "🟢" if v <= 1 else "🟡",
                       "🟢 0-1 · 🟡 1-2 · 🔴 2 üstü veya eksi"),
    "current_ratio": (lambda v: "🔴" if v < 1 else "🟢" if 1.5 <= v <= 3 else "🟡",
                      "🟢 1,5-3 · 🟡 1-1,5 veya 3 üstü · 🔴 1 altı"),
}


def temel(r):
    satirlar = []
    for alan, ad, aciklama in RASYOLAR:
        v = r.get(alan)
        renk, aralik = ARALIKLAR[alan]
        satirlar.append((ad, "—" if v is None else f"{renk(v)} {v:.2f}", f"{aciklama}<br>{aralik}"))
    return satirlar


RASYO_NOTU = ("<p><small>Aralıklar genel kabullerdir, sektöre göre değişir. Bankalarda borç/özkaynak ve "
              "cari oran anlamlı değildir. Yüksek enflasyon kârlılığı olduğundan iyi gösterebilir. "
              "Yeşil, hissenin yükseleceği anlamına gelmez.</small></p>")


VADELER = (1, 3, 5, 10, 20)  # işlem günü


def vade_getirileri(d, s):
    """Her gün için: ertesi açılışta al, N. gün kapanışta sat; hedef veya stop görülürse erken çık."""
    stop, hedef = s["stop"], s["hedef"]
    giris = d["Open"].shift(-1)
    alinabilir = (giris <= d["Close"] * (1 + MAKS_BOSLUK)) & (giris > stop) & (giris < hedef) & s["likit"]
    sonuc = {}
    for n in VADELER:
        cikis = d["Close"].shift(-n)
        tam = cikis.notna()  # vadesi henüz dolmayan işlemler sayılmaz
        for k in range(n, 0, -1):  # sondan başa: ilk hedef/stop günü geçerli olur
            acilis = d["Open"].shift(-k)
            satis = pd.Series(np.minimum(stop, acilis), index=d.index)  # boşlukla düşerse açılıştan
            kar = pd.Series(np.maximum(hedef, acilis), index=d.index)
            cikis = cikis.mask(d["High"].shift(-k) >= hedef, kar)
            cikis = cikis.mask(d["Low"].shift(-k) <= stop, satis)  # aynı gün ikisi de varsa stop say
            cikis = cikis.mask(acilis >= hedef, acilis)  # hedefin üstünde açıldıysa önce o gerçekleşir
        sonuc[n] = (cikis / giris - 1 - MALIYET)[alinabilir & tam].dropna()
    return sonuc


def vade_testi(d, s):
    return {n: (g[s["puan"].reindex(g.index) >= MIN_PUAN], g) for n, g in vade_getirileri(d, s).items()}


def kurallar_listesi(d, s, genislik):
    """Yarışacak kurallar: her biri gün gün True/False."""
    c, o, v = d["Close"], d["Open"], d["Volume"]
    o20, o50, o200 = c.rolling(20).mean(), c.rolling(50).mean(), c.rolling(200).mean()
    fark = c.diff()
    art = fark.clip(lower=0).ewm(alpha=1 / 14, adjust=False).mean()
    az = (-fark.clip(upper=0)).ewm(alpha=1 / 14, adjust=False).mean()
    rsi = 100 * art / (art + az)
    hacim = v / v.shift().rolling(20).mean()
    piyasa = genislik.reindex(d.index) > 0.5
    return {
        "Şu anki kural (3/4)": s["puan"] >= MIN_PUAN,
        "Şu anki kural + piyasa güçlü": (s["puan"] >= MIN_PUAN) & piyasa,
        "Düşen hissede tepki": (rsi < 35) & (c > o),
        "Yükselişte geri çekilme": (c > o200) & (rsi < 45),
        "Güçlü hacimli kırılım": (c > d["High"].shift().rolling(20).max()) & (hacim > 2) & (c > o50),
        "Güçlü momentum": (c / c.shift(60) > 1.2) & (c > o20),
    }


def yaris_tablosu(yaris, sinir):
    """Her kuralı eski dönem ve son 1 yıl için ayrı ayrı gösterir."""
    govde = ""
    for ad, vadeler in yaris.items():
        hucreler, umut = "", True
        for n in (5, 10):
            x, hepsi = vadeler[n]
            for donem in (lambda t: t.index < sinir, lambda t: t.index >= sinir):
                a, b = x[donem(x)], hepsi[donem(hepsi)]
                if len(a) < 30 or len(b) == 0:
                    hucreler += "<td>—</td>"
                    umut = False
                    continue
                ort = a.mean() * 100
                umut = umut and ort > 0 and a.mean() > b.mean()
                hucreler += f"<td class={'art' if ort > 0 else 'eks'}>{ort:+.2f}</td>"
        govde += f"<tr><td>{'⭐ ' if umut else ''}{ad}</td>{hucreler}</tr>"
    return ("<div class=r><b>🏁 Kural yarışı (ortalama %)</b><table><tr><th>Kural</th><th>5 gün eski</th>"
            "<th>5 gün son yıl</th><th>10 gün eski</th><th>10 gün son yıl</th></tr>" + govde +
            "</table><small>⭐ = dört sütunun hepsinde hem artıda hem kuralsız alımdan iyi. Yıldız yoksa hiçbir kural "
            "güvenilir değil. Yıldız da garanti değildir: çok kural denenince biri şans eseri iyi çıkabilir.</small></div>")


def vade_tablosu(vade):
    satirlar = ""
    for n, (sinyal, hepsi) in vade.items():
        if len(sinyal) == 0 or len(hepsi) == 0:
            continue
        ort, kiyas = sinyal.mean() * 100, hepsi.mean() * 100
        satirlar += (f"<tr><td>{n} gün</td><td>%{(sinyal > 0).mean() * 100:.0f}</td>"
                     f"<td class={'art' if ort > 0 else 'eks'}>{ort:+.2f}</td><td>{kiyas:+.2f}</td>"
                     f"<td class={'art' if ort > kiyas else 'eks'}>{ort - kiyas:+.2f}</td></tr>")
    return ("<div class=r><b>Kaç gün tutulsaydı?</b><table><tr><th>Süre</th><th>Kazanan</th>"
            "<th>Ortalama %</th><th>Kuralsız %</th><th>Fark</th></tr>" + satirlar +
            "</table><small>Süre işlem günüdür. Komisyon düşülmüştür, hedef ve stop uygulanmıştır. "
            "Uzun sürede artı çıkması piyasanın genel yükselişinden olabilir; Fark sütununa bakın.</small></div>")


ARAMA = """<div class=r><b>🔍 Hisse ara</b>
<form id=ara><input id=kod list=kodlar placeholder="Hisse kodu, ör. THYAO" autocomplete=off>
<datalist id=kodlar>SECENEKLER</datalist><button>Göster</button></form><div id=sonuc></div></div>
<script>
document.getElementById('ara').addEventListener('submit', async e => {
  e.preventDefault();
  const kod = document.getElementById('kod').value.trim().toLocaleUpperCase('en-US').replace(/İ/g, 'I');
  const kutu = document.getElementById('sonuc');
  if (!/^[A-Z0-9]+$/.test(kod)) { kutu.textContent = 'Hisse kodunu yazın.'; return; }
  kutu.textContent = 'Aranıyor…';
  try {
    const cevap = await fetch('h/' + kod + '.html', {cache: 'no-cache'});
    kutu.innerHTML = cevap.ok ? await cevap.text() : 'Bu kod için veri yok.';
  } catch (hata) { kutu.textContent = 'Bağlantı hatası, tekrar deneyin.'; }
});
</script>"""


def gunluk(veriler, son_gun, gun_sayisi=25):
    """Son günlerin seçimlerini, o günkü yorumu ve sonrasında olanı listeler."""
    sayim = pd.Series([t for d in veriler.values() for t in d.index[-gun_sayisi * 3:]]).value_counts()
    gunler = sorted((t for t, n in sayim.items() if n >= len(veriler) * 0.5 and t <= son_gun),
                    reverse=True)[:gun_sayisi]
    hesap = {kod: hesapla(d)[0] for kod, d in veriler.items()}
    bloklar = ""
    for sira, gun in enumerate(gunler):
        secim = []
        for kod, s in hesap.items():
            if gun in s.index and s.at[gun, "likit"] and not s.at[gun, "riskli"] and s.at[gun, "puan"] >= MIN_PUAN:
                secim.append((s.at[gun, "puan"], -s.at[gun, "oynaklik"], kod))
        satirlar = ""
        for puan, _, kod in sorted(secim, reverse=True)[:LISTE_SAYISI]:
            d, s = veriler[kod], hesap[kod]
            i = d.index.get_loc(gun)
            sonra = d.iloc[i + 1:]
            if len(sonra) == 0:
                sonuc = "<span>⏳ Sonuç henüz belli değil.</span>"
            else:
                giris, stop = sonra["Open"].iloc[0], s.at[gun, "stop"]
                ertesi = (sonra["Close"].iloc[0] / d["Close"].iloc[i] - 1) * 100
                parcalar = [f"<b class={'art' if ertesi > 0 else 'eks'}>Ertesi gün {ertesi:+.1f}%</b>"]
                for n in (5, 10):
                    if len(sonra) >= n:
                        yuzde = (sonra["Close"].iloc[n - 1] / giris - 1) * 100
                        parcalar.append(f"<span class={'art' if yuzde > 0 else 'eks'}>{n}. gün {yuzde:+.1f}%</span>")
                    else:
                        parcalar.append(f"<span>⏳ {n}. gün bekleniyor</span>")
                sonuc = " · ".join(parcalar)
                for no, (ac, yk, dk) in enumerate(sonra[["Open", "High", "Low"]].iloc[:10].to_numpy(), 1):
                    if ac >= s.at[gun, "hedef"]:
                        sonuc += f" · 🎯 {no}. gün hedef geldi"
                        break
                    if dk <= stop:
                        sonuc += f" · ⛔ {no}. gün stop oldu"
                        break
                    if yk >= s.at[gun, "hedef"]:
                        sonuc += f" · 🎯 {no}. gün hedef geldi"
                        break
                if "🎯" in sonuc or "⛔" in sonuc:  # işlem kapandıysa bekleme yazısı gösterme
                    sonuc = " · ".join(x for x in sonuc.split(" · ") if "⏳" not in x)
                if giris > d["Close"].iloc[i] * (1 + MAKS_BOSLUK):
                    sonuc = parcalar[0] + " · 🚫 Açılışta kaçtı, alınmadı"
            metin = " ".join(yorum(d.iloc[:i + 1])[:3])
            satirlar += (f"<li><b>{html.escape(kod)}{' ⭐' if puan >= GUCLU_PUAN else ''}</b> · {puan}/4 · {d['Close'].iloc[i]:.2f} TL · 🎯 {s.at[gun, 'hedef']:.2f} · ⛔ {s.at[gun, 'stop']:.2f}"
                         f"<small>{metin}</small>{sonuc}</li>")
        bloklar += (f"<details{' open' if sira == 0 else ''}><summary>{gun:%d.%m.%Y} · {len(secim)} hisse"
                    f"</summary><ul>{satirlar or '<li>Koşulu sağlayan hisse yoktu.</li>'}</ul></details>")
    return ("<div class=r><b>📅 Günlük yorum defteri</b><br><small>Her günün en yüksek puanlı 5 hissesi (⭐ = 4 koşulun 4'ü de sağlanmış). "
            "Ertesi gün: o günün kapanışına göre değişim. 5. ve 10. gün: ertesi açılışta alındığı varsayımıyla, komisyonsuz. Geçmiş günler bugünkü "
            "kural ve verilerle yeniden hesaplanır.</small>" + bloklar + "</div>")


def kart(sira, a):
    d, kod = a["d"], html.escape(a["kod"])
    degisim = (d["Close"].iloc[-1] / d["Close"].iloc[-2] - 1) * 100
    destek, direnc = d["Low"].iloc[-21:-1].min(), d["High"].iloc[-21:-1].max()
    hedef_yuzde = (a["hedef"] / a["kapanis"] - 1) * 100
    stop_yuzde = (a["stop"] / a["kapanis"] - 1) * 100
    adet = int(10000 // a["kapanis"])
    hedef_tl = (a["hedef"] - a["kapanis"]) * adet
    stop_tl = (a["stop"] - a["kapanis"]) * adet
    tl_satiri = (f"<p>10.000 TL'lik alımda ({adet} lot):<br>🎯 Hedefte <b class=art>{hedef_tl:+,.0f} TL</b> · "
                 f"⛔ Stopta <b class=eks>{stop_tl:+,.0f} TL</b></p>").replace(",", ".") if adet else ""
    saglanan = [n for n in ACIKLAMA if n in a["nedenler"]]
    eksik = [n for n in ACIKLAMA if n not in a["nedenler"]]
    ozet = f"4 koşuldan <b>{a['puan']}</b> tanesi sağlanıyor."
    if eksik:
        ozet += " Eksik: " + ", ".join(eksik) + "."
    maddeler = "".join(
        f"<li class={'e' if n in saglanan else 'h'}><b>{'✅' if n in saglanan else '❌'} {ACIKLAMA[n][0]}</b>"
        f"<small>{ACIKLAMA[n][1]}</small></li>" for n in ACIKLAMA)

    haber = a["haber"]
    tehlike = ""
    if haber and any(re.search("tedbir|brüt takas|yasağ|yasak", b.replace("İ", "i").lower()) for b, _, _ in haber):
        tehlike = "<p class=t>⚠️ Haberlerde borsa tedbiri veya kısıtlama geçiyor. Riski yüksek.</p>"
    if a.get("riskli"):
        tehlike += "<p class=t>⚠️ Riskli: çok oynak, çok hızlı yükselmiş veya aşırı alımda. Listeye alınmaz.</p>"
    if a["odul"] < MIN_ODUL:
        tehlike += "<p class=t>⚠️ Hedefteki kazanç, stoptaki riske göre düşük.</p>"
    if a.get("kontrolsuz"):
        tehlike += "<p class=t>⚠️ Tedbir haberi kontrolü yapılamadı.</p>"
    if haber is False:
        adres = f"https://news.google.com/search?q={kod}+hisse&hl=tr&gl=TR&ceid=TR:tr"
        liste = f"<li><a href='{adres}'>{kod} haberlerini aç</a></li>"
    elif haber is None:
        liste = "<li>Haberler alınamadı.</li>"
    else:
        liste = "".join(
            f"<li>{etiket(b)} <a href='{html.escape(l)}'>{html.escape(b)}</a> <small>{t}</small></li>"
            for b, l, t in haber) or "<li>Son 7 günde bu hisse için başlık bulunamadı.</li>"
    yorumlar = "".join(f"<li>{x}</li>" for x in yorum(d))

    return f"""<article><header><span class=no>{sira}</span><h2>{kod}{' ⭐' if a["puan"] >= GUCLU_PUAN else ''}</h2>
<div class=f><b>{a['kapanis']:.2f} TL</b><span class={'art' if degisim >= 0 else 'eks'}>{degisim:+.2f}% · {a['gun']}</span></div></header>
<div class=cubuk>{''.join(f"<i class={'d' if i < a['puan'] else 'b'}></i>" for i in range(4))}</div>
<p>{ozet}</p>{tehlike}
<p>🛒 <b>En fazla alış: {a['kapanis'] * (1 + MAKS_BOSLUK):.2f} TL</b><br><small>Bunun üstündeyse peşinden koşma, işlemi pas geç.</small></p>
<div class=sv><div><small>🎯 Hedef ({hedef_yuzde:+.1f}%)</small><b class=art>{a['hedef']:.2f}</b></div>
<div><small>⛔ Stop ({stop_yuzde:+.1f}%)</small><b class=eks>{a['stop']:.2f}</b></div></div>
<details><summary>Ayrıntılar</summary>
{tl_satiri}
<p>⚖️ Kazanç / risk: <b class={'art' if a["odul"] >= MIN_ODUL else 'eks'}>{a["odul"]:.1f}</b></p>
<div class=sv><div><small>Destek (alt sınır)</small><b>{destek:.2f}</b></div>
<div><small>Direnç (üst sınır)</small><b>{direnc:.2f}</b></div></div>
{grafik(d)}
<details><summary>Koşullar ne diyor?</summary><ul>{maddeler}</ul></details>
<details><summary>Finansal rasyolar</summary>{tablo(temel(a.get('rasyo', {})))}{RASYO_NOTU}</details>
<details><summary>Teknik göstergeler</summary>{tablo(teknik(d))}</details>
<details><summary>Grafik yorumu</summary><ul>{yorumlar}</ul></details>
<details><summary>Haberler</summary><ul>{liste}</ul></details></details></article>"""


STIL = """:root{color-scheme:dark}*{box-sizing:border-box}
body{font-family:system-ui,sans-serif;max-width:640px;margin:auto;padding:16px;background:#0b0f14;color:#e7e9ea;line-height:1.45}
h1{margin:4px 0;font-size:28px}a{color:#6cb6ff;text-decoration:none}small{color:#8b98a5}
article,.r{background:#161d26;border:1px solid #263241;border-radius:18px;padding:16px;margin:16px 0}
header{display:flex;align-items:center;gap:10px}h2{margin:0;font-size:22px}
.no{background:#2563eb;border-radius:50%;width:28px;height:28px;display:grid;place-items:center;font-size:14px}
.f{margin-left:auto;text-align:right;display:flex;flex-direction:column}.f b{font-size:20px}
.f span{font-size:13px}.art{color:#3ddc84}.eks{color:#ff6b6b}
.cubuk{display:flex;gap:5px;margin-top:12px}.cubuk i{flex:1;height:8px;border-radius:9px}.d{background:#3ddc84}.b{background:#2d3a47}
.sv{display:grid;grid-template-columns:repeat(2,1fr);gap:8px;margin:10px 0}
.sv div{background:#0f151d;border-radius:10px;padding:8px;display:flex;flex-direction:column;justify-content:space-between}.sv small{font-size:11px}
details{border-top:1px solid #263241;padding:10px 0 0;margin-top:10px}summary{cursor:pointer;font-weight:600}
ul{padding:0;list-style:none}li{margin:10px 0;font-size:14px}li small{display:block}
.o{display:flex;justify-content:space-between;gap:12px}
table{width:100%;border-collapse:collapse;margin:10px 0;font-size:13px}td,th{padding:6px 2px;text-align:right;border-bottom:1px solid #263241}td:first-child,th:first-child{text-align:left}
form{display:flex;gap:8px;margin-top:10px}input,button{font:inherit;border-radius:10px;border:1px solid #263241;padding:10px}input{flex:1;min-width:0;background:#0f151d;color:#e7e9ea;text-transform:uppercase}button{background:#2563eb;color:#fff;border:0}
#sonuc article{margin-bottom:0}
body{padding-bottom:90px}section[hidden]{display:none}
nav{position:fixed;left:0;right:0;bottom:0;display:flex;background:#121922;border-top:1px solid #263241;padding:6px 0 calc(6px + env(safe-area-inset-bottom))}
nav a{flex:1;display:flex;flex-direction:column;align-items:center;font-size:20px;color:#8b98a5}nav span{font-size:12px}nav a.secili{color:#6cb6ff;font-weight:700}
input::placeholder{text-transform:none}.dik input:not(#pkod){text-transform:none}.dik{flex-direction:column}.dik input{flex:none;width:100%}article button{padding:8px 16px}.gri{background:#2d3a47}
.u,.t{padding:12px;border-radius:12px;font-size:14px}.u{background:#3a2e0b;border:1px solid #a37f12;color:#ffe7a3}
.t{background:#3b1418;border:1px solid #a3303a}"""


PORTFOY = r"""<div class=r><b>💼 İşlem ekle</b>
<form id=ekle class=dik>
<input id=pkod placeholder="Hisse kodu" required autocomplete=off>
<input id=palis type=number step=0.01 min=0.01 placeholder="Alış fiyatı (TL)" required>
<input id=plot type=number step=1 min=1 placeholder="Lot (adet)" required>
<input id=ptarih type=date required>
<input id=pstop type=number step=0.01 min=0 placeholder="Stop (boşsa otomatik)">
<input id=phedef type=number step=0.01 min=0 placeholder="Hedef (boşsa otomatik)">
<input id=psatis type=number step=0.01 min=0.01 placeholder="Satış fiyatı (TL)" hidden>
<button>Kaydet</button><button type=button id=pvazgec class=gri hidden>Vazgeç</button></form><p id=pmesaj></p></div>
<p id=pzaman><small></small></p><div id=ozet class=r></div><div id=acik></div><div id=kapali></div>
<p><small>Kayıtlar yalnızca bu cihazın bu tarayıcısında tutulur, başkası göremez. Tarayıcı verilerini silersen
kayıtlar da silinir. Fiyatlar anlık değildir: seans içinde en az 15 dakika gecikmeli, bazen daha fazla. Stop emrini aracı kurumuna gir. Kâr-zarar tutarlarına komisyon dahil değildir.</small></p>
<script>
(() => {
  const ANAHTAR = 'bist-islemler';
  const $ = id => document.getElementById(id);
  const tl = x => x.toLocaleString('tr-TR', {minimumFractionDigits: 2, maximumFractionDigits: 2}) + ' TL';
  let fiyat = {}, canli = {}, liste = [], duzenlenen = null;
  try { liste = JSON.parse(localStorage.getItem(ANAHTAR)) || []; } catch (h) {}
  const sakla = () => {
    try { localStorage.setItem(ANAHTAR, JSON.stringify(liste)); }
    catch (h) { $('pmesaj').textContent = '⚠️ Bu tarayıcı kayıt tutamıyor (gizli sekme olabilir).'; }
  };
  const brut = (i, satis) => (satis - i.alis) * i.lot;
  const kar = brut;
  const sayi = x => x.toLocaleString('tr-TR', {minimumFractionDigits: 2, maximumFractionDigits: 2});
  const renkli = (x, yuzde) => `<b class="${x >= 0 ? 'art' : 'eks'}">${tl(x)} (${yuzde >= 0 ? '+' : ''}${yuzde.toFixed(1)}%)</b>`;
  const bugun = () => new Date().toLocaleDateString('sv-SE');
  const son = kod => canli.fiyat && canli.fiyat[kod] && canli.an > (fiyat._an || 0)
    ? [canli.fiyat[kod], canli.zaman] : fiyat[kod];
  function ciz() {
    const aylar = {};
    let acik = '', kapali = '', acikKar = 0, netKar = 0, yatan = 0, hacim = 0, ayHacim = 0, pozisyon = 0;
    const ay = bugun().slice(0, 7);
    liste.forEach((i, no) => {
      const f = son(i.kod), satis = i.satis || (f && f[0]);
      const alisTutar = i.alis * i.lot, satisTutar = i.satis ? i.satis * i.lot : 0;
      hacim += alisTutar + satisTutar;
      if (i.tarih.startsWith(ay)) ayHacim += alisTutar;
      if ((i.satisTarih || i.tarih).startsWith(ay)) ayHacim += satisTutar;
      if (!i.satis) pozisyon += alisTutar;
      const k = satis ? kar(i, satis) : null, y = satis ? k / (i.alis * i.lot) * 100 : 0;
      let durum = '';
      if (!i.satis && f) {
        if (i.stop && f[0] <= i.stop) durum = '<p class=t>⛔ Son fiyat stop seviyesinde veya altında.</p>';
        else if (i.hedef && f[0] >= i.hedef) durum = '<p class=u>🎯 Son fiyat hedefe ulaştı.</p>';
      }
      const olasi = (ad, x) => x ? `${ad}: <b class="${kar(i, x) >= 0 ? 'art' : 'eks'}">${tl(kar(i, x))}</b><br>` : '';
      const tahmin = i.satis ? '' : '<p>' + olasi('🎯 Hedefte satarsan', i.hedef) + olasi('⛔ Stopta satarsan', i.stop) + '</p>';
      const kart = `<article><header><h2>${i.kod}</h2><div class=f>${k === null ? 'Fiyat yok' : renkli(k, y)}</div></header>
        <p>${i.lot} lot · Alış ${tl(i.alis)} · ${i.tarih.split('-').reverse().join('.')}<br>
        ${i.satis ? 'Satış ' + tl(i.satis) : 'Son fiyat ' + (f ? tl(f[0]) + ' (' + f[1] + ')' : '—')}<br>
        İşlem tutarı: alış ${tl(alisTutar)}${i.satis ? ' · satış ' + tl(satisTutar) : ''}<br>
        ⛔ Stop ${i.stop ? tl(i.stop) : '—'} · 🎯 Hedef ${i.hedef ? tl(i.hedef) : '—'}</p>${tahmin}${durum}
        ${i.satis ? '' : `<button data-kapat="${no}">Sattım</button> `}<button class=gri data-duzenle="${no}">Düzenle</button> <button class=gri data-sil="${no}">Sil</button></article>`;
      if (i.satis) {
        const gun = i.satisTarih || i.tarih, m = aylar[gun.slice(0, 7)] ||= {adet: 0, kazanan: 0, kar: 0, maliyet: 0};
        m.adet++; m.kazanan += k > 0 ? 1 : 0; m.kar += k; m.maliyet += alisTutar; netKar += k;
        kapali += `<tr><td><b>${i.kod}</b><br><small>${gun.split('-').reverse().join('.')} · ${i.lot} lot</small></td>
          <td>${sayi(i.alis)}<br>${sayi(i.satis)}</td><td class="${k >= 0 ? 'art' : 'eks'}">${sayi(k)}<br>${y >= 0 ? '+' : ''}${y.toFixed(1)}%</td>
          <td><button class=gri data-duzenle="${no}" title="Düzenle">✏️</button> <button class=gri data-sil="${no}" title="Sil">🗑️</button></td></tr>`;
      }
      else { acik += kart; if (k !== null) { acikKar += k; yatan += i.alis * i.lot; } }
    });
    $('ozet').innerHTML = `Açık işlemler: ${renkli(acikKar, yatan ? acikKar / yatan * 100 : 0)}<br>Kapanan işlemler toplamı: <b class="${netKar >= 0 ? 'art' : 'eks'}">${tl(netKar)}</b><hr>Toplam işlem hacmim: <b>${tl(hacim)}</b><br>Bu ayki işlem hacmim: <b>${tl(ayHacim)}</b><br>Açık pozisyon tutarı: <b>${tl(pozisyon)}</b>`;
    $('acik').innerHTML = acik || '<p>Açık işlem yok.</p>';
    const aylik = Object.keys(aylar).sort().reverse().map(a => {
      const m = aylar[a], ad = new Date(a + '-15').toLocaleDateString('tr-TR', {month: 'long', year: 'numeric'});
      return `<tr><td>${ad}</td><td>${m.adet}</td><td>${m.kazanan} / ${m.adet - m.kazanan}</td>
        <td class="${m.kar >= 0 ? 'art' : 'eks'}">${sayi(m.kar)}<br>${m.kar >= 0 ? '+' : ''}${(m.kar / m.maliyet * 100).toFixed(1)}%</td></tr>`;
    }).join('');
    $('kapali').innerHTML = kapali ? `<div class=r><b>📆 Aylık durum</b><table><tr><th>Ay</th><th>Satış</th><th>Kârlı / Diğer</th><th>Kâr/Zarar (TL)</th></tr>${aylik}</table></div>
      <div class=r><b>Satılanlar</b><table><tr><th>Hisse</th><th>Alış<br>Satış</th><th>Kâr/Zarar (TL)</th><th></th></tr>${kapali}</table></div>` : '';
  }
  $('ekle').addEventListener('submit', e => {
    e.preventDefault();
    const kod = $('pkod').value.trim().toLocaleUpperCase('en-US').replace(/İ/g, 'I');
    if (!/^[A-Z0-9]+$/.test(kod) || (Object.keys(fiyat).length && !fiyat[kod])) { $('pmesaj').textContent = 'Bu hisse kodu bulunamadı.'; return; }
    const f = fiyat[kod] || [];
    const otomatik = n => f[n] ? Math.round(+$('palis').value * f[n] / f[0] * 100) / 100 : 0;
    const eski = duzenlenen === null ? {} : liste[duzenlenen];
    const kayit = {...eski, kod, alis: +$('palis').value, lot: +$('plot').value, tarih: $('ptarih').value,
                   stop: +$('pstop').value || otomatik(2), hedef: +$('phedef').value || otomatik(3)};
    if (eski.satis) kayit.satis = +$('psatis').value || eski.satis;
    if (duzenlenen === null) liste.push(kayit); else liste[duzenlenen] = kayit;
    sakla(); bitir(); $('pmesaj').textContent = kod + ' kaydedildi.'; ciz();
  });
  function bitir() {
    duzenlenen = null; $('ekle').reset(); $('ptarih').value = bugun();
    $('psatis').hidden = $('pvazgec').hidden = true; $('pmesaj').textContent = '';
  }
  $('pvazgec').addEventListener('click', bitir);
  $('portfoy').addEventListener('click', e => {
    const {kapat, sil, duzenle} = e.target.dataset;
    if (duzenle !== undefined) {
      const i = liste[duzenle];
      bitir(); duzenlenen = +duzenle;
      $('pkod').value = i.kod; $('palis').value = i.alis; $('plot').value = i.lot; $('ptarih').value = i.tarih;
      $('pstop').value = i.stop || ''; $('phedef').value = i.hedef || ''; $('psatis').value = i.satis || '';
      $('psatis').hidden = !i.satis; $('pvazgec').hidden = false;
      $('pmesaj').textContent = i.kod + ' düzenleniyor.'; window.scrollTo(0, 0);
      return;
    }
    if (kapat !== undefined) {
      const v = prompt(liste[kapat].kod + ' satış fiyatı (TL):');
      const satis = v && +v.replace(',', '.');
      if (!(satis > 0)) return;
      liste[kapat].satis = satis; liste[kapat].satisTarih = bugun(); bitir();
    } else if (sil !== undefined && confirm('Bu kayıt silinsin mi?')) { liste.splice(sil, 1); bitir(); }
    else return;
    sakla(); ciz();
  });
  const canliAl = () => fetch('https://raw.githubusercontent.com/DEPO/canli/fiyat.json?t=' + Date.now(), {cache: 'no-store'})
    .then(c => c.ok ? c.json() : Promise.reject()).then(v => {
      canli = v; $('pzaman').textContent = 'Fiyat yenileme: ' + v.zaman + ' (gecikmeli veri)'; ciz();
    }).catch(() => { if (!canli.zaman) $('pzaman').textContent = 'Seans içi fiyat henüz yok, akşam kapanışı gösteriliyor.'; });
  bitir(); ciz();
  fetch('fiyat.json', {cache: 'no-cache'}).then(c => c.json()).then(v => { fiyat = v; ciz(); })
    .catch(() => { $('pmesaj').textContent = 'Fiyatlar alınamadı, sayfayı yenileyin.'; });
  canliAl();
  setInterval(canliAl, 5 * 60 * 1000);
})();
</script>"""


SEKME = """<script>
function sekme() {
  const kimlik = ['liste', 'ara-sayfa', 'portfoy', 'defter', 'testler'];
  const secili = kimlik.includes(location.hash.slice(1)) ? location.hash.slice(1) : 'liste';
  for (const k of kimlik) document.getElementById(k).hidden = k !== secili;
  for (const a of document.querySelectorAll('nav a')) a.classList.toggle('secili', a.hash === '#' + secili);
  window.scrollTo(0, 0);
}
addEventListener('hashchange', sekme);
sekme();
</script>"""


def sayfa(adaylar, sinyal, hepsi, tarih, taranan, vade, arama, defter, yaris):
    def ozet(x):
        if len(x) == 0:
            return "veri yok"
        return f"her 100 işlemde kazanan {(x > 0).mean() * 100:.0f}, işlem başı ortalama %{x.mean() * 100:+.2f}"

    if len(sinyal) and sinyal.mean() > 0:
        baslik = "Kural geçmişte artıda, ama gelecek için garanti değil."
    else:
        baslik = "⚠️ Dikkat: Bu kural geçmişte para kaybettirdi. Listeye bakıp alım yapma."
    kartlar = "".join(kart(i, a) for i, a in enumerate(adaylar, 1)) or "<p>Bugün koşulu sağlayan hisse yok.</p>"

    return f"""<!doctype html><html lang=tr><head><meta charset=utf-8>
<meta name=viewport content="width=device-width,initial-scale=1"><meta name=theme-color content="#0b0f14"><meta name=apple-mobile-web-app-capable content=yes>
<link rel=manifest href=manifest.json><link rel=icon href=simge-192.png><link rel=apple-touch-icon href=simge-180.png><title>BIST Tarama</title>
<style>{STIL}</style></head><body>
<h1>📈 BIST Tarama</h1><small>Veri günü: {tarih} · {taranan} hisse tarandı</small>
<section id=liste>
<div class=r><details style="border:0;margin:0;padding:0"><summary>Nasıl okunur?</summary><ul>
<li><b>⭐ Yıldız</b><small>4 koşulun 4'ü de sağlanmış. Yükseleceği garanti değildir.</small></li>
<li><b>Puan çubuğu</b><small>Her yeşil parça sağlanan bir koşul. Yükselme ihtimali yüzdesi değildir.</small></li>
<li><b>🎯 Hedef / ⛔ Stop</b><small>Stop, son 10 günün desteğinin biraz altı; hedef, üstteki en yakın direnç (yoksa oynaklığa göre). Hedef, fiyatın oraya ulaşacağı anlamına gelmez. 10 günde ikisi de gelmezse kapanışta çıkılır.</small></li>
<li><b>Destek / Direnç</b><small>Son 20 günün en düşük ve en yüksek fiyatı.</small></li>
<li><b>Haber işaretleri</b><small>🟢 olumlu, 🔴 olumsuz, ⚪ belirsiz. Otomatiktir, yanılabilir.</small></li></ul></details></div>
<p><small>Günün en fazla 5 hissesi (en az 3/4 koşul). Sıralama: önce koşul puanı, eşitlikte daha az oynak olan. Riskli görünenler listede yok. Bu sıra kazanma ihtimali değildir.</small></p>
{kartlar}
<p><small>Yatırım tavsiyesi değildir. Veriler ücretsiz kaynaklardan gelir, hatalı veya eksik olabilir.
Test yalnızca bugün işlem gören hisseleri kapsadığı için sonuçlar olduğundan iyi görünebilir.</small></p>
<div class=u><b>{baslik}</b><br><br>10 gün tutulsaydı<br>Bu kural: {ozet(sinyal)}<br>Kuralsız alım: {ozet(hepsi)}</div>
</section>
<section id=ara-sayfa>{arama}</section>
<section id=portfoy>{PORTFOY.replace('KOMISYON', f'{MALIYET * 100:g}').replace('DEPO', os.environ.get('GITHUB_REPOSITORY', 'MuhammedAli012/Bist-Tarama'))}</section>
<section id=defter>{defter}</section>
<section id=testler>{yaris}
{vade_tablosu(vade)}</section>
<nav><a href="#liste">📋<span>Liste</span></a><a href="#ara-sayfa">🔍<span>Ara</span></a><a href="#portfoy">💼<span>Portföy</span></a><a href="#defter">📅<span>Defter</span></a><a href="#testler">🏁<span>Testler</span></a></nav>
{SEKME}</body></html>"""


def simge(boyut):
    """Uygulama simgesi: koyu zemin üzerinde yükselen yeşil çubuklar (PNG)."""
    zemin, yesil = bytes((11, 15, 20)), bytes((38, 194, 129))
    cubuklar = [(0.22, 0.34, 0.58), (0.44, 0.56, 0.44), (0.66, 0.78, 0.24)]  # sol, sağ, üst
    satirlar = b""
    for y in range(boyut):
        satirlar += b"\x00" + b"".join(
            yesil if any(a <= x / boyut < b and u <= y / boyut < 0.76 for a, b, u in cubuklar) else zemin
            for x in range(boyut))

    def parca(tur, veri):
        return struct.pack(">I", len(veri)) + tur + veri + struct.pack(">I", zlib.crc32(tur + veri))

    return (b"\x89PNG\r\n\x1a\n" + parca(b"IHDR", struct.pack(">IIBBBBB", boyut, boyut, 8, 2, 0, 0, 0))
            + parca(b"IDAT", zlib.compress(satirlar, 9)) + parca(b"IEND", b""))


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
    vadeler = {n: ([], []) for n in VADELER}
    tum_kartlar = {}
    # Piyasa genişliği: 50 günlük ortalamasının üstündeki hisselerin oranı
    ustunde = pd.DataFrame({k: (d["Close"] > d["Close"].rolling(50).mean()).astype(float)
                            for k, d in veriler.items()})
    genislik = ustunde.mean(axis=1)
    yaris = {}
    eski_yontem, yeni_yontem = [], []
    sinir = son_gun - pd.DateOffset(years=1)
    for kod, d in veriler.items():
        s, kurallar = hesapla(d)
        a, b = gecmis_test(d, s)
        sinyaller.append(a)
        tumu.append(b)
        eski_yontem.append(yontem_sonucu(d, s, "eski_stop", "eski_hedef"))
        yeni_yontem.append(yontem_sonucu(d, s, "stop", "hedef"))
        getiriler = vade_getirileri(d, s)
        for ad, maske in kurallar_listesi(d, s, genislik).items():
            for n in (5, 10):
                g = getiriler[n]
                kova = yaris.setdefault(ad, {5: ([], []), 10: ([], [])})[n]
                kova[0].append(g[maske.reindex(g.index).fillna(False).astype(bool)])
                kova[1].append(g)
        for n, (x, y) in vade_testi(d, s).items():
            vadeler[n][0].append(x)
            vadeler[n][1].append(y)
        son = s.iloc[-1]
        tum_kartlar[kod] = bilgi = (dict(kod=kod, puan=int(son["puan"]), d=d, riskli=bool(son["riskli"]), oynaklik=float(son["oynaklik"]), kapanis=son["kapanis"], gun=f"{d.index[-1]:%d.%m}",
                                stop=son["stop"], hedef=son["hedef"], odul=float(son["odul"]), hacim=son["hacim"],
                                nedenler=[n for n, var in kurallar.iloc[-1].items() if var], likit=bool(son["likit"])))
        if d.index[-1] >= son_gun and son["likit"]:
            adaylar.append(bilgi)
    # En güvenilirden aşağı: önce puan, eşitlikte daha az oynak olan
    adaylar.sort(key=lambda x: (-x["puan"], x["oynaklik"]))
    toplam = sum(a["puan"] >= MIN_PUAN and not a["riskli"] for a in adaylar)
    oranlar = rasyolar()
    secilen = []
    for a in (x for x in adaylar if not x["riskli"] and x["puan"] >= MIN_PUAN):
        sonuc = risk_haberi(a["kod"])
        if sonuc:
            continue
        a["kontrolsuz"] = sonuc is None
        a["rasyo"] = oranlar.get(a["kod"], {})
        a["haber"] = haberler(a["kod"])
        secilen.append(a)
        if len(secilen) == LISTE_SAYISI:
            break
    tarih = f"{son_gun:%d.%m.%Y} (güncellendi {datetime.now(ZoneInfo('Europe/Istanbul')):%d.%m %H:%M})"
    simdi = datetime.now(ZoneInfo("Europe/Istanbul"))
    if son_gun.date() == simdi.date() and (simdi.hour, simdi.minute) < (18, 30):
        tarih += " · ⏱️ Seans açık: liste geçici, gün içinde değişir"
    os.makedirs("site/h", exist_ok=True)
    for kod, a in tum_kartlar.items():
        ek = "" if a["likit"] else "<p class=t>⚠️ İşlem hacmi düşük: alıp satmak zor olabilir.</p>"
        kopya = dict(a, rasyo=oranlar.get(kod, {}), haber=a.get("haber", False))
        with open(f"site/h/{kod}.html", "w", encoding="utf-8") as f:
            f.write(ek + kart("🔍", kopya))
    with open("site/fiyat.json", "w", encoding="utf-8") as f:
        json.dump({"_an": int(datetime.now().timestamp()), **{k: [round(float(a["kapanis"]), 2), a["gun"], round(float(a["stop"]), 2), round(float(a["hedef"]), 2)]
                   for k, a in tum_kartlar.items()}}, f, allow_nan=False)
    with open("site/manifest.json", "w", encoding="utf-8") as f:
        json.dump({"name": "BIST Tarama", "short_name": "BIST", "start_url": "./", "display": "standalone",
                   "background_color": "#0b0f14", "theme_color": "#0b0f14",
                   "icons": [{"src": f"simge-{n}.png", "sizes": f"{n}x{n}", "type": "image/png",
                              "purpose": "any maskable"} for n in (192, 512)]}, f)
    for n in (180, 192, 512):
        with open(f"site/simge-{n}.png", "wb") as f:
            f.write(simge(n))
    with open("site/index.html", "w", encoding="utf-8") as f:
        f.write(sayfa(secilen, pd.concat(vadeler[10][0]), pd.concat(vadeler[10][1]), tarih, len(veriler),
                     {n: (pd.concat(x), pd.concat(y)) for n, (x, y) in vadeler.items()},
                     ARAMA.replace("SECENEKLER", "".join(f"<option value={k}>" for k in sorted(tum_kartlar))),
                     gunluk(veriler, son_gun),
                     yaris_tablosu({a: {n: (pd.concat(x), pd.concat(y)) for n, (x, y) in v.items()}
                                    for a, v in yaris.items()}, sinir)
                     + yontem_tablosu(pd.concat(eski_yontem), pd.concat(yeni_yontem))))
    print(f"Tamam: {len(veriler)} hisse, {toplam} hisse koşulu sağlıyor")


if __name__ == "__main__":
    main()
