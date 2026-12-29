"""BIST taraması: her akşam aday hisseleri puanlar ve site/index.html üretir."""
import html
import json
import math
import os
import re
import struct
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
import zlib
from datetime import datetime
from email.utils import parsedate_to_datetime
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import yfinance as yf

MALIYET = 0.004        # al + sat toplam komisyon ve fiyat kayması (%0,4 varsayım)
MIN_CIRO = 50_000_000  # 20 günlük ortanca günlük işlem hacmi (TL)
MIN_PUAN = 3           # 4 kuraldan en az kaçı sağlanmalı
ENDEKS_KODU = "XU100.IS"
GECMIS_DOSYA = "site/gecmis.json"
MAX_GECMIS_GUN = 120
TV_SCAN_URL = "https://scanner.tradingview.com/turkey/scan"
USER_AGENT = "Mozilla/5.0"


def _tv_tara(sutunlar):
    istek = urllib.request.Request(
        TV_SCAN_URL,
        data=json.dumps({"columns": sutunlar, "range": [0, 2000]}).encode(),
        headers={"Content-Type": "application/json", "User-Agent": USER_AGENT},
    )
    with urllib.request.urlopen(istek, timeout=30) as cevap:
        return json.load(cevap)["data"]


def _turkce_kucult(metin):
    return metin.replace("İ", "i").replace("I", "ı").lower()


def hisse_listesi():
    satirlar = _tv_tara(["name", "type"])
    return sorted({x["d"][0] for x in satirlar if x["d"][1] == "stock"})


def son_seans():
    """TradingView'den her hissenin son seans değerleri."""
    satirlar = _tv_tara(["name", "open", "high", "low", "close", "volume"])
    sonuc = {}
    for x in satirlar:
        kod, *degerler = x["d"]
        if None in degerler:
            continue
        o, h, l, c, v = degerler
        if o > 0 and c > 0 and h >= l and h >= max(o, c) and l <= min(o, c) and v >= 0:
            sonuc[kod] = degerler
    return sonuc


def temizle(d):
    """Tekrarlı tarihleri ve hatalı OHLCV satırlarını temizler."""
    d = d.dropna(subset=["Open", "High", "Low", "Close", "Volume"])
    d = d[~d.index.duplicated(keep="last")].sort_index()
    gecerli = (
        (d["Open"] > 0)
        & (d["Close"] > 0)
        & (d["High"] >= d["Low"])
        & (d["Volume"] >= 0)
    )
    return d[gecerli]


def tamamla(veriler, seans, son_gun):
    """Kaynak son günü yalnızca bazı hisselerde verdiyse eksikleri doldurur."""
    sayi = 0
    for kod, d in veriler.items():
        if d.index[-1] >= son_gun or kod not in seans:
            continue
        o, h, l, c, v = seans[kod]
        eski = d.iloc[-1]
        if abs(c - eski["Close"]) < 0.005 and v == eski["Volume"]:
            continue  # yeni bilgi yok
        if not 0.75 < c / eski["Close"] < 1.25:
            continue  # bölünme veya hatalı veri olabilir
        yeni = pd.DataFrame([dict(Open=o, High=h, Low=l, Close=c, Volume=v)], index=[son_gun])
        veriler[kod] = pd.concat([d, yeni])
        sayi += 1
    print(f"{son_gun:%d.%m} günü {sayi} hissede TradingView'den tamamlandı")


def fiyatlar(kodlar):
    for i in range(0, len(kodlar), 100):
        parca = [k + ".IS" for k in kodlar[i:i + 100]]
        veri = yf.download(
            parca,
            period="3y",
            auto_adjust=True,
            group_by="ticker",
            progress=False,
            threads=True,
        )
        if veri.empty:
            continue
        if isinstance(veri.columns, pd.MultiIndex):
            mevcut = set(veri.columns.get_level_values(0))
            for s in parca:
                if s in mevcut:
                    d = temizle(veri[s])
                    if len(d) > 80:
                        yield s[:-3], d
        elif len(parca) == 1:
            d = temizle(veri)
            if len(d) > 80:
                yield parca[0][:-3], d


def _tek_veri_duzelt(veri):
    if isinstance(veri.columns, pd.MultiIndex):
        if "Close" in veri.columns.get_level_values(0):
            veri = veri.droplevel(1, axis=1)
        elif "Close" in veri.columns.get_level_values(-1):
            veri = veri.droplevel(0, axis=1)
    return temizle(veri)


def endeks_getirisi(son_gun):
    """BIST 100 (XU100.IS) için vade bazında ileriye dönük getiri serileri."""
    try:
        ham = yf.download(ENDEKS_KODU, period="3y", auto_adjust=True, progress=False)
        if ham is None or ham.empty:
            print("BIST 100 (XU100.IS) verisi boş döndü.")
            return {}
        d = _tek_veri_duzelt(ham)
        d = d[d.index <= son_gun]
        if len(d) < 30:
            print("BIST 100 (XU100.IS) verisi yetersiz.")
            return {}
        giris = d["Open"].shift(-1)
        sonuc = {}
        for n in VADELER:
            cikis = d["Close"].shift(-n)
            seri = (cikis / giris - 1 - MALIYET).replace([np.inf, -np.inf], np.nan).dropna()
            sonuc[n] = seri
        return sonuc
    except Exception as hata:
        print(f"BIST 100 (XU100.IS) alınamadı: {hata}")
        return {}


def _rsi_serisi(c, periyot=14):
    fark = c.diff()
    art = fark.clip(lower=0).ewm(alpha=1 / periyot, adjust=False).mean()
    az = (-fark.clip(upper=0)).ewm(alpha=1 / periyot, adjust=False).mean()
    toplam = art + az
    return (100 * art / toplam.replace(0, np.nan)).fillna(50.0)


def _atr_serisi(d, periyot=14):
    c, h, l = d["Close"], d["High"], d["Low"]
    tr = pd.concat([h - l, (h - c.shift()).abs(), (l - c.shift()).abs()], axis=1).max(axis=1)
    # Wilder's RMA: teknik göstergeler ve stop/hedef aynı ATR tanımını kullanır.
    return tr.ewm(alpha=1 / periyot, adjust=False).mean()


def hesapla(d):
    c, h, l, v = d["Close"], d["High"], d["Low"], d["Volume"]
    o20, o50 = c.rolling(20).mean(), c.rolling(50).mean()
    rsi = _rsi_serisi(c)
    atr = _atr_serisi(d)
    hacim_ort = v.shift().rolling(20).mean().replace(0, np.nan)
    hacim = v / hacim_ort
    kurallar = pd.DataFrame({
        "Yükselen trend": (c > o20) & (o20 > o50),
        "Hacim artışı": hacim > 1.5,
        "RSI 50-70": rsi.between(50, 70),
        "20 günün zirvesi aşıldı": c > h.shift().rolling(20).max(),
    })
    sonuc = pd.DataFrame(index=d.index)
    sonuc["puan"] = kurallar.sum(axis=1).astype(int)
    sonuc["kapanis"] = c
    sonuc["o20"] = o20
    sonuc["o50"] = o50
    sonuc["rsi"] = rsi
    sonuc["atr"] = atr
    sonuc["stop"] = c - 1.5 * atr
    sonuc["hedef"] = c + 3.0 * atr  # stop mesafesinin 2 katı (1:2 R/R)
    sonuc["hacim"] = hacim
    sonuc["likit"] = (c * v).rolling(20).median() >= MIN_CIRO
    return sonuc, kurallar


OLUMLU = (
    r"(?<!\w)(rekor\w*|sözleşme\w*|ihale\w*|anlaşma\w*|temettü\w*|bedelsiz|"
    r"geri alım\w*|sipariş\w*|yatırım teşvik\w*|kâr artış\w*|kârını artır\w*|tavan\w*)(?!\w)"
)
OLUMSUZ = (
    r"(?<!\w)(zarar(?!-)\w*|ceza\w*|soruşturma\w*|iptal\w*|tedbir\w*|bedelli|"
    r"iflas\w*|konkordato\w*|taban\w*|sert düşüş\w*|hisse satış\w*|devre kesici|"
    r"yasağ\w*|yasak\w*|kısıtlama\w*|brüt takas)(?!\w)"
)
TEHLIKE = r"(?<!\w)(tedbir\w*|brüt takas|yasağ\w*|yasak\w*|kısıtlama\w*)(?!\w)"


def etiket(baslik):
    b = _turkce_kucult(baslik)
    iyi, kotu = bool(re.search(OLUMLU, b)), bool(re.search(OLUMSUZ, b))
    if iyi == kotu:
        return "⚪"
    return "🟢" if iyi else "🔴"


def haberler(kod):
    """Son 7 günün en yeni 4 başlığı. Alınamazsa None döner."""
    adres = "https://news.google.com/rss/search?" + urllib.parse.urlencode(
        {"q": f"{kod} hisse when:7d", "hl": "tr", "gl": "TR", "ceid": "TR:tr"}
    )
    try:
        istek = urllib.request.Request(adres, headers={"User-Agent": USER_AGENT})
        with urllib.request.urlopen(istek, timeout=20) as cevap:
            kok = ET.fromstring(cevap.read())
        ilgili = [
            o for o in kok.iter("item")
            if o.findtext("pubDate") and re.search(rf"\b{re.escape(kod)}\b", o.findtext("title") or "")
        ]
        ogeler = sorted(
            ilgili,
            reverse=True,
            key=lambda o: parsedate_to_datetime(o.findtext("pubDate")),
        )[:4]
        sonuc = []
        for o in ogeler:
            link = o.findtext("link") or ""
            if not link.startswith(("https://", "http://")):
                continue
            tarih = f"{parsedate_to_datetime(o.findtext('pubDate')):%d.%m}"
            sonuc.append((o.findtext("title") or "", link, tarih))
        return sonuc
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
        # Üst/alt etiketlerin kesilmemesi için dikey boşluk bırakılır.
        return 214 - (v - alt) / ((ust - alt) or 1) * 194

    ic = ""
    for i in range(4):  # yatay çizgiler ve fiyat ekseni
        v = alt + (ust - alt) * i / 3
        ic += (
            f'<line x1="0" x2="{en}" y1="{y(v):.1f}" y2="{y(v):.1f}" stroke="#263241"/>'
            f'<text x="398" y="{y(v) + 3:.1f}" text-anchor="end" fill="#8b98a5" font-size="10">{v:.2f}</text>'
        )
    for v, renk, ad in ((direnc, "#ffb020", "Direnç"), (destek, "#b58cff", "Destek")):
        etiket_y = max(12.0, y(v) - 4) if ad == "Direnç" else min(223.0, y(v) + 11)
        ic += (
            f'<line x1="0" x2="{en}" y1="{y(v):.1f}" y2="{y(v):.1f}" stroke="{renk}" stroke-dasharray="5 4"/>'
            f'<text x="2" y="{etiket_y:.1f}" fill="{renk}" font-size="10">{ad} {v:.2f}</text>'
        )
    azami = son["Volume"].max() or 1
    for i, (o, h, l, k, v) in enumerate(son[["Open", "High", "Low", "Close", "Volume"]].to_numpy()):
        renk = "#26c281" if k >= o else "#f0524f"
        ic += (
            f'<line x1="{x(i):.1f}" x2="{x(i):.1f}" y1="{y(h):.1f}" y2="{y(l):.1f}" stroke="{renk}"/>'
            f'<rect x="{x(i) - adim * .35:.1f}" y="{y(max(o, k)):.1f}" width="{adim * .7:.1f}" '
            f'height="{max(y(min(o, k)) - y(max(o, k)), 1):.1f}" fill="{renk}"/>'
            f'<rect x="{x(i) - adim * .35:.1f}" y="{285 - v / azami * 45:.1f}" width="{adim * .7:.1f}" '
            f'height="{v / azami * 45:.1f}" fill="{renk}" opacity="0.5"/>'
        )
    for seri, renk in ((o20, "#f5d442"), (o50, "#4aa8ff")):
        parcalar = []
        aktif = []
        for i, v in enumerate(seri):
            if np.isnan(v):
                if len(aktif) > 1:
                    parcalar.append(aktif)
                aktif = []
            else:
                aktif.append(f"{x(i):.1f},{y(v):.1f}")
        if len(aktif) > 1:
            parcalar.append(aktif)
        for p in parcalar:
            ic += f'<polyline points="{" ".join(p)}" fill="none" stroke="{renk}" stroke-width="1.6"/>'
    for i, hiza in ((0, "start"), (n // 2, "middle"), (n - 1, "end")):
        ic += (
            f'<text x="{x(i):.1f}" y="300" text-anchor="{hiza}" fill="#8b98a5" '
            f'font-size="10">{son.index[i]:%d.%m}</text>'
        )
    ic += '<text x="0" y="237" fill="#8b98a5" font-size="10">Hacim</text>'
    return (
        f'<svg viewBox="0 0 400 305" width="100%">{ic}</svg>'
        "<p><small>Yeşil mum: gün yükselişle kapandı · Kırmızı: düşüşle · "
        "Sarı çizgi: 20 gün ort. · Mavi: 50 gün ort.</small></p>"
    )


def yorum(d, s=None):
    c = d["Close"]
    son = c.iloc[-1]
    if s is not None and len(s) == len(d):
        o20, o50 = s["o20"].iloc[-1], s["o50"].iloc[-1]
        rsi = s["rsi"].iloc[-1]
        hacim = s["hacim"].iloc[-1]
    else:
        o20, o50 = c.rolling(20).mean().iloc[-1], c.rolling(50).mean().iloc[-1]
        rsi = _rsi_serisi(c).iloc[-1]
        hacim_ort = d["Volume"].iloc[-21:-1].mean()
        hacim = d["Volume"].iloc[-1] / hacim_ort if hacim_ort else np.nan
    destek, direnc = d["Low"].iloc[-21:-1].min(), d["High"].iloc[-21:-1].max()
    macd = c.ewm(span=12, adjust=False).mean() - c.ewm(span=26, adjust=False).mean()
    sinyal = macd.ewm(span=9, adjust=False).mean()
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
    cumleler.append("MACD: momentum " + ("yukarı yönlü." if macd.iloc[-1] > sinyal.iloc[-1] else "zayıflıyor."))
    if pd.notna(hacim):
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


def borc_ozkaynak_normalize(sonuc):
    """TradingView debt_to_equity alanının oran mı yüzde mi geldiğini piyasa medyanıyla doğrular."""
    pozitif = [
        float(v["debt_to_equity"])
        for v in sonuc.values()
        if v.get("debt_to_equity") is not None
        and isinstance(v.get("debt_to_equity"), (int, float))
        and math.isfinite(v["debt_to_equity"])
        and v["debt_to_equity"] > 0
    ]
    if len(pozitif) < 30:
        notu = "Borç/Özkaynak birimi kontrol edilemedi (yetersiz örnek)."
        print(notu)
        return sonuc, notu
    pozitif.sort()
    n = len(pozitif)
    medyan = pozitif[n // 2] if n % 2 else (pozitif[n // 2 - 1] + pozitif[n // 2]) / 2
    if medyan > 10:
        for v in sonuc.values():
            de = v.get("debt_to_equity")
            if de is not None and isinstance(de, (int, float)) and math.isfinite(de):
                v["debt_to_equity"] = de / 100.0
        notu = f"Borç/Özkaynak yüzde ölçeğinde algılandı, 100'e bölündü (ham medyan: {medyan:.1f})."
    else:
        notu = f"Borç/Özkaynak oran (katsayı) ölçeğinde doğrulandı (medyan: {medyan:.2f})."
    print(notu)
    return sonuc, notu


def rasyolar():
    """Önce tek istekte dener; hata olursa alan alan çekerek kısmi veriyi korur."""
    alanlar = [alan for alan, _, _ in RASYOLAR]
    sonuc = {}
    try:
        for x in _tv_tara(["name"] + alanlar):
            kod, *degerler = x["d"]
            sonuc[kod] = dict(zip(alanlar, degerler))
        return borc_ozkaynak_normalize(sonuc)
    except Exception as hata:
        print(f"Toplu rasyo alınamadı, tek tek deneniyor: {hata}")
    for alan in alanlar:
        try:
            for x in _tv_tara(["name", alan]):
                sonuc.setdefault(x["d"][0], {})[alan] = x["d"][1]
        except Exception as hata:
            print(f"Rasyo alınamadı ({alan}): {hata}")
    return borc_ozkaynak_normalize(sonuc)


def teknik(d, s=None):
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
    atr = s["atr"] if s is not None else _atr_serisi(d)
    atr_guvenli = atr.replace(0, np.nan)
    yukari, asagi = h.diff(), -l.diff()
    arti = yukari.where((yukari > asagi) & (yukari > 0), 0).ewm(alpha=1 / 14, adjust=False).mean() / atr_guvenli
    eksi = asagi.where((asagi > yukari) & (asagi > 0), 0).ewm(alpha=1 / 14, adjust=False).mean() / atr_guvenli
    toplam_di = (arti + eksi).replace(0, np.nan)
    adx = (100 * (arti - eksi).abs() / toplam_di).ewm(alpha=1 / 14, adjust=False).mean()
    ekle("ADX (trend gücü)", adx.iloc[-1], "25 üstü güçlü trend; yönünü söylemez.")
    ekle("Günlük oynaklık (%)", atr.iloc[-1] / son * 100, "Ortalama günlük fiyat aralığı (ATR). Yüksekse risk yüksek.")
    return satir


def tablo(satirlar):
    return "<ul>" + "".join(
        f'<li class="o"><span><b>{ad}</b><small>{ac}</small></span><b>{deger}</b></li>'
        for ad, deger, ac in satirlar
    ) + "</ul>"


ARALIKLAR = {  # alan: (renk kuralı, açıklama)
    "price_earnings_ttm": (
        lambda v: "🔴" if v <= 0 else "🟢" if v <= 10 else "🟡" if v <= 20 else "🔴",
        "🟢 0-10 ucuz · 🟡 10-20 orta · 🔴 20 üstü pahalı veya zarar",
    ),
    "price_book_fq": (
        lambda v: "🔴" if v <= 0 or v > 3 else "🟢" if v <= 1.5 else "🟡",
        "🟢 0-1,5 · 🟡 1,5-3 · 🔴 3 üstü veya eksi",
    ),
    "return_on_equity": (
        lambda v: "🟢" if v >= 30 else "🟡" if v >= 15 else "🔴",
        "🟢 30 üstü · 🟡 15-30 · 🔴 15 altı",
    ),
    "net_margin": (
        lambda v: "🟢" if v >= 10 else "🟡" if v >= 0 else "🔴",
        "🟢 10 üstü · 🟡 0-10 · 🔴 eksi (zarar)",
    ),
    "debt_to_equity": (
        lambda v: "🔴" if v < 0 or v > 2 else "🟢" if v <= 1 else "🟡",
        "🟢 0-1 · 🟡 1-2 · 🔴 2 üstü veya eksi",
    ),
    "current_ratio": (
        lambda v: "🔴" if v < 1 else "🟢" if 1.5 <= v <= 3 else "🟡",
        "🟢 1,5-3 · 🟡 1-1,5 veya 3 üstü · 🔴 1 altı",
    ),
}


def temel(r):
    satirlar = []
    for alan, ad, aciklama in RASYOLAR:
        v = r.get(alan)
        renk, aralik = ARALIKLAR[alan]
        deger = "—" if v is None or pd.isna(v) else f"{renk(v)} {v:.2f}"
        satirlar.append((ad, deger, f"{aciklama}<br>{aralik}"))
    return satirlar


RASYO_NOTU = (
    "<p><small>Aralıklar genel kabullerdir, sektöre göre değişir. Bankalarda borç/özkaynak ve "
    "cari oran anlamlı değildir. Yüksek enflasyon kârlılığı olduğundan iyi gösterebilir. "
    "Yeşil, hissenin yükseleceği anlamına gelmez.</small></p>"
)


VADELER = (1, 3, 5, 10, 20)  # işlem günü


def vade_getirileri(d, s):
    """Her gün için: ertesi açılışta al, N. gün kapanışta sat; hedef veya stop görülürse erken çık."""
    stop, hedef = s["stop"], s["hedef"]
    giris = d["Open"].shift(-1)
    alinabilir = (
        (giris > 0)
        & (giris < d["Close"] * 1.095)
        & (giris > stop)
        & (giris < hedef)
        & s["likit"]
    )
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
        ham = (cikis / giris - 1 - MALIYET)[alinabilir & tam]
        sonuc[n] = ham.replace([np.inf, -np.inf], np.nan).dropna()
    return sonuc


def kurallar_listesi(d, s, genislik):
    """Yarışacak kurallar: her biri gün gün True/False."""
    c, o = d["Close"], d["Open"]
    o200 = c.rolling(200).mean()
    rsi, hacim, o20, o50 = s["rsi"], s["hacim"], s["o20"], s["o50"]
    piyasa = genislik.reindex(d.index) > 0.5
    return {
        "Şu anki kural (3/4)": s["puan"] >= MIN_PUAN,
        "Şu anki kural + piyasa güçlü": (s["puan"] >= MIN_PUAN) & piyasa,
        "Düşen hissede tepki": (rsi < 35) & (c > o),
        "Yükselişte geri çekilme": (c > o200) & (rsi < 45),
        "Güçlü hacimli kırılım": (c > d["High"].shift().rolling(20).max()) & (hacim > 2) & (c > o50),
        "Güçlü momentum": (c / c.shift(60) > 1.2) & (c > o20),
    }


def _birles(seri_listesi):
    return pd.concat(seri_listesi) if seri_listesi else pd.Series(dtype=float)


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
                hucreler += (
                    f'<td class="{"art" if ort > 0 else "eks"}">'
                    f'{ort:+.2f}<br><small>n={len(a)}</small></td>'
                )
        govde += f"<tr><td>{'⭐ ' if umut else ''}{ad}</td>{hucreler}</tr>"
    return (
        '<div class="r"><b>🏁 Kural yarışı (ortalama %)</b><div class="ts"><table><tr><th>Kural</th><th>5 gün eski</th>'
        "<th>5 gün son yıl</th><th>10 gün eski</th><th>10 gün son yıl</th></tr>" + govde +
        "</table></div><small>⭐ = dört sütunun hepsinde hem artıda hem kuralsız alımdan iyi. Yıldız yoksa hiçbir kural "
        "güvenilir değil. Yıldız da garanti değildir: çok kural denenince biri şans eseri iyi çıkabilir. "
        "n = işlem sayısı (uç değerler ortalamayı şişirebilir).</small></div>"
    )


def vade_tablosu(vade, xu_getiriler=None):
    xu_getiriler = xu_getiriler or {}
    xu_var = any(len(xu_getiriler.get(n, ())) > 0 for n in vade)
    baslik_xu = "<th>BIST 100</th>" if xu_var else ""
    satirlar = ""
    for n, (sinyal, hepsi) in vade.items():
        if len(sinyal) == 0 or len(hepsi) == 0:
            continue
        ort, medyan, kiyas = sinyal.mean() * 100, sinyal.median() * 100, hepsi.mean() * 100
        hucre_xu = ""
        if xu_var:
            xu_seri = xu_getiriler.get(n)
            hucre_xu = f"<td>{xu_seri.mean() * 100:+.2f}</td>" if xu_seri is not None and len(xu_seri) else "<td>—</td>"
        satirlar += (
            f"<tr><td>{n} gün</td><td>{len(sinyal)}</td><td>%{(sinyal > 0).mean() * 100:.0f}</td>"
            f'<td class="{"art" if ort > 0 else "eks"}">{ort:+.2f}</td>'
            f"<td>{medyan:+.2f}</td><td>{kiyas:+.2f}</td>{hucre_xu}"
            f'<td class="{"art" if ort > kiyas else "eks"}">{ort - kiyas:+.2f}</td></tr>'
        )
    xu_not = (
        " BIST 100 sütunu aynı vade için XU100.IS açılış-kapanış getirisidir (stop/hedef uygulanmadan)."
        if xu_var else ""
    )
    return (
        '<div class="r"><b>Kaç gün tutulsaydı?</b><div class="ts"><table><tr><th>Süre</th><th>İşlem</th><th>Kazanan</th>'
        f"<th>Ort. %</th><th>Medyan</th><th>Kuralsız</th>{baslik_xu}<th>Fark</th></tr>" + satirlar +
        "</table></div><small>Süre işlem günüdür. Komisyon düşülmüştür, hedef ve stop uygulanmıştır. "
        "Uzun sürede artı çıkması piyasanın genel yükselişinden olabilir; Fark sütununa bakın. "
        f"Taban kilitlenmelerinde stop emri daha kötü fiyattan gerçekleşebilir.{xu_not}</small></div>"
    )


ARAMA = """<div class="r"><b>🔍 Hisse ara</b>
<form id="ara"><input id="kod" list="kodlar" placeholder="Hisse kodu, ör. THYAO" autocomplete="off">
<datalist id="kodlar">SECENEKLER</datalist><button>Göster</button></form><div id="sonuc"></div></div>
<script>
document.getElementById('ara').addEventListener('submit', async e => {
  e.preventDefault();
  const kod = document.getElementById('kod').value.trim().toLocaleUpperCase('tr-TR')
    .replace(/İ/g, 'I').replace(/Ş/g, 'S').replace(/Ğ/g, 'G')
    .replace(/Ü/g, 'U').replace(/Ö/g, 'O').replace(/Ç/g, 'C');
  const kutu = document.getElementById('sonuc');
  if (!/^[A-Z0-9]+$/.test(kod)) { kutu.textContent = 'Hisse kodunu yazın.'; return; }
  kutu.textContent = 'Aranıyor…';
  try {
    const cevap = await fetch('h/' + kod + '.html', {cache: 'no-cache'});
    kutu.innerHTML = cevap.ok ? await cevap.text() : 'Bu kod için veri yok.';
  } catch (hata) { kutu.textContent = 'Bağlantı hatası, tekrar deneyin.'; }
});
</script>"""


def gecmis_yukle(yol=GECMIS_DOSYA):
    if not os.path.exists(yol):
        return {}
    try:
        with open(yol, encoding="utf-8") as f:
            veri = json.load(f)
        return veri if isinstance(veri, dict) else {}
    except Exception as hata:
        print(f"Geçmiş kayıt okunamadı ({yol}): {hata}")
        return {}


def gecmis_kaydet(gecmis, son_gun, secilen, hesaplar, veriler, yol=GECMIS_DOSYA):
    """Günün gerçek seçimlerini dondurarak JSON dosyasına ekler; eski günlere dokunmaz."""
    gun_str = f"{son_gun:%Y-%m-%d}"
    kayitlar = []
    for a in secilen:
        kod = a["kod"]
        metin = " ".join(yorum(veriler[kod], hesaplar[kod])[:3])
        kayitlar.append({
            "kod": kod,
            "puan": int(a["puan"]),
            "kapanis": round(float(a["kapanis"]), 4),
            "hedef": round(float(a["hedef"]), 4),
            "stop": round(float(a["stop"]), 4),
            "ozet": metin,
        })
    guncel = dict(gecmis)
    guncel[gun_str] = kayitlar
    sirali = dict(sorted(guncel.items(), reverse=True)[:MAX_GECMIS_GUN])
    os.makedirs(os.path.dirname(yol) or ".", exist_ok=True)
    with open(yol, "w", encoding="utf-8") as f:
        json.dump(sirali, f, ensure_ascii=False, indent=2)
    return sirali


def _islem_ozeti(kapanis_gun, hedef, stop, sonra):
    """Bir seçimin sonraki işlem günlerindeki sonucunu ve hedef/stop durumunu döner."""
    if len(sonra) == 0:
        return "<span>⏳ Sonuç henüz belli değil.</span>", None
    giris = float(sonra["Open"].iloc[0])
    if giris <= 0 or kapanis_gun <= 0:
        return "<span>Veri yetersiz.</span>", None
    ertesi = (float(sonra["Close"].iloc[0]) / kapanis_gun - 1) * 100
    parcalar = [f'<b class="{"art" if ertesi > 0 else "eks"}">Ertesi gün {ertesi:+.1f}%</b>']
    for n in (5, 10):
        if len(sonra) >= n:
            yuzde = (float(sonra["Close"].iloc[n - 1]) / giris - 1) * 100
            parcalar.append(
                f'<span class="{"art" if yuzde > 0 else "eks"}">{n}. gün {yuzde:+.1f}%</span>'
            )
        else:
            parcalar.append(f"<span>⏳ {n}. gün bekleniyor</span>")
    kapandi, durum = "", None
    for no, (ac, yk, dk) in enumerate(sonra[["Open", "High", "Low"]].iloc[:10].to_numpy(), 1):
        if ac >= hedef:
            kapandi = f"🎯 {no}. gün hedef (açılışta %{(ac / giris - 1) * 100:+.1f})"
            durum = "hedef"
            break
        if dk <= stop:
            cikis = min(stop, ac)
            kapandi = f"⛔ {no}. gün stop (%{(cikis / giris - 1) * 100:+.1f})"
            durum = "stop"
            break
        if yk >= hedef:
            kapandi = f"🎯 {no}. gün hedef (%{(hedef / giris - 1) * 100:+.1f})"
            durum = "hedef"
            break
    if kapandi:
        parcalar = [p for p in parcalar if "⏳" not in p] + [kapandi]
    return " · ".join(parcalar), durum


def gunluk(veriler, hesaplar, son_gun, gun_sayisi=25, haric_gunler=None):
    """Kayıt öncesi günler için bugünkü kural ve verilerle yeniden hesaplanan liste."""
    haric_gunler = haric_gunler or set()
    sayim = pd.Series([t for d in veriler.values() for t in d.index[-gun_sayisi * 3:]]).value_counts()
    gunler = sorted(
        (
            t for t, n in sayim.items()
            if n >= len(veriler) * 0.5 and t <= son_gun and f"{t:%Y-%m-%d}" not in haric_gunler
        ),
        reverse=True,
    )[:gun_sayisi]
    bloklar = ""
    for gun in gunler:
        secim = []
        for kod, s in hesaplar.items():
            if gun in s.index and bool(s.at[gun, "likit"]) and int(s.at[gun, "puan"]) >= MIN_PUAN:
                secim.append((int(s.at[gun, "puan"]), float(s.at[gun, "hacim"]), kod))
        satirlar = ""
        for puan, _, kod in sorted(secim, reverse=True)[:5]:
            d, s = veriler[kod], hesaplar[kod]
            i = d.index.get_loc(gun)
            sonra = d.iloc[i + 1:]
            sonuc, _ = _islem_ozeti(float(d["Close"].iloc[i]), float(s.at[gun, "hedef"]), float(s.at[gun, "stop"]), sonra)
            metin = " ".join(yorum(d.iloc[:i + 1], s.iloc[:i + 1])[:3])
            satirlar += (
                f"<li><b>{html.escape(kod)}</b> · {puan}/4 · {d['Close'].iloc[i]:.2f} TL · "
                f"🎯 {s.at[gun, 'hedef']:.2f} · ⛔ {s.at[gun, 'stop']:.2f}"
                f"<small>{metin}</small>{sonuc}</li>"
            )
        bloklar += (
            f"<details><summary>{gun:%d.%m.%Y} · {len(secim)} hisse</summary>"
            f"<ul>{satirlar or '<li>Koşulu sağlayan hisse yoktu.</li>'}</ul></details>"
        )
    return bloklar


def defter_olustur(gecmis, veriler, hesaplar, son_gun, gun_sayisi=25):
    """Gerçek kaydedilen günleri öncelikli gösterir; kayıt öncesi günleri ayrı katlar."""
    kayitli_bloklar = ""
    hedef_say = stop_say = 0
    kayitli_gunler = sorted(gecmis.keys(), reverse=True)[:gun_sayisi]
    for sira, gun_str in enumerate(kayitli_gunler):
        gun_ts = pd.Timestamp(gun_str)
        secim = gecmis[gun_str] or []
        satirlar = ""
        for k in secim:
            kod = k["kod"]
            if kod in veriler:
                sonra = veriler[kod][veriler[kod].index > gun_ts]
                sonuc, durum = _islem_ozeti(float(k["kapanis"]), float(k["hedef"]), float(k["stop"]), sonra)
                if durum == "hedef":
                    hedef_say += 1
                elif durum == "stop":
                    stop_say += 1
            else:
                sonuc = "<span>Güncel fiyat verisi yok.</span>"
            satirlar += (
                f"<li><b>{html.escape(kod)}</b> · {int(k['puan'])}/4 · {float(k['kapanis']):.2f} TL · "
                f"🎯 {float(k['hedef']):.2f} · ⛔ {float(k['stop']):.2f}"
                f"<small>{html.escape(k.get('ozet', ''))}</small>{sonuc}</li>"
            )
        kayitli_bloklar += (
            f"<details{' open' if sira == 0 else ''}><summary>📌 {gun_ts:%d.%m.%Y} · {len(secim)} kayıtlı hisse"
            f"</summary><ul>{satirlar or '<li>Bu gün koşulu sağlayan hisse yoktu.</li>'}</ul></details>"
        )
    ozet_satir = ""
    if hedef_say + stop_say > 0:
        ozet_satir = (
            f'<p><small>Gerçek kayıtlarda kapanan <b>{hedef_say + stop_say}</b> işlemin '
            f'<b>{hedef_say}</b> tanesi hedefe (🎯), <b>{stop_say}</b> tanesi stopa (⛔) ulaştı.</small></p>'
        )
    eski_bloklar = gunluk(veriler, hesaplar, son_gun, gun_sayisi=gun_sayisi, haric_gunler=set(gecmis.keys()))
    eski_bolum = ""
    if eski_bloklar:
        eski_bolum = (
            "<details><summary>↺ Kayıt öncesi günler (yeniden hesaplanan)</summary>"
            "<small>Bu günler o akşam kaydedilmedi; bugünkü kural ve verilerle geriye dönük hesaplanır.</small>"
            + eski_bloklar + "</details>"
        )
    return (
        '<div class="r"><b>📅 Günlük yorum defteri</b><br><small>📌 işaretli günler tarama çalıştığı akşam '
        '<code>site/gecmis.json</code> dosyasına dondurularak kaydedilir ve sonraki günlerle gerçek sonucu '
        "izlenir. 5. ve 10. gün getirileri ertesi açılıştan, komisyonsuzdur.</small>"
        + ozet_satir + kayitli_bloklar + eski_bolum + "</div>"
    )


def kart(sira, a):
    d, s, kod = a["d"], a.get("s"), html.escape(a["kod"])
    degisim = (d["Close"].iloc[-1] / d["Close"].iloc[-2] - 1) * 100
    destek, direnc = d["Low"].iloc[-21:-1].min(), d["High"].iloc[-21:-1].max()
    hedef_yuzde = (a["hedef"] / a["kapanis"] - 1) * 100
    stop_yuzde = (a["stop"] / a["kapanis"] - 1) * 100
    saglanan = [n for n in ACIKLAMA if n in a["nedenler"]]
    eksik = [n for n in ACIKLAMA if n not in a["nedenler"]]
    ozet = f"4 koşuldan <b>{a['puan']}</b> tanesi sağlanıyor."
    if eksik:
        ozet += " Eksik: " + ", ".join(eksik) + "."
    maddeler = "".join(
        f'<li class="{"e" if n in saglanan else "h"}"><b>{"✅" if n in saglanan else "❌"} {ACIKLAMA[n][0]}</b>'
        f"<small>{ACIKLAMA[n][1]}</small></li>"
        for n in ACIKLAMA
    )
    rozetler = f'<div class="rz"><span>RSI: <b>{a["rsi"]:.0f}</b></span>'
    if pd.notna(a["hacim"]):
        rozetler += f'<span>Hacim: <b>{a["hacim"]:.1f}×</b></span>'
    rozetler += '<span>Risk/Ödül: <b>1:2</b></span></div>'

    haber = a["haber"]
    tehlike = ""
    if haber and any(re.search(TEHLIKE, _turkce_kucult(b)) for b, _, _ in haber):
        tehlike = '<p class="t">⚠️ Haberlerde borsa tedbiri veya kısıtlama geçiyor. Riski yüksek.</p>'
    if haber is False:
        sorgu = urllib.parse.quote(f"{a['kod']} hisse")
        adres = f"https://news.google.com/search?q={sorgu}&hl=tr&gl=TR&ceid=TR:tr"
        liste = f'<li><a href="{adres}" target="_blank" rel="noopener noreferrer">{kod} haberlerini aç</a></li>'
    elif haber is None:
        liste = "<li>Haberler alınamadı.</li>"
    else:
        liste = "".join(
            f'<li>{etiket(b)} <a href="{html.escape(l, quote=True)}" target="_blank" rel="noopener noreferrer">'
            f"{html.escape(b)}</a> <small>{t}</small></li>"
            for b, l, t in haber
        ) or "<li>Son 7 günde bu hisse için başlık bulunamadı.</li>"
    yorumlar = "".join(f"<li>{x}</li>" for x in yorum(d, s))

    return f"""<article><header><span class="no">{sira}</span><h2>{kod}</h2>
<div class="f"><b>{a['kapanis']:.2f} TL</b><span class="{'art' if degisim >= 0 else 'eks'}">{degisim:+.2f}% · {a['gun']}</span></div></header>
<div class="cubuk">{''.join(f'<i class="{"d" if i < a["puan"] else "b"}"></i>' for i in range(4))}</div>
<p>{ozet}</p>{rozetler}{tehlike}
<div class="sv"><div><small>🎯 Hedef ({hedef_yuzde:+.1f}%)</small><b class="art">{a['hedef']:.2f}</b></div>
<div><small>⛔ Stop ({stop_yuzde:+.1f}%)</small><b class="eks">{a['stop']:.2f}</b></div>
<div><small>Destek (alt sınır)</small><b>{destek:.2f}</b></div>
<div><small>Direnç (üst sınır)</small><b>{direnc:.2f}</b></div></div>
{grafik(d)}
<details><summary>Koşullar ne diyor?</summary><ul>{maddeler}</ul></details>
<details><summary>Finansal rasyolar</summary>{tablo(temel(a.get('rasyo', {})))}{RASYO_NOTU}{f'<p><small>{html.escape(a["de_notu"])}</small></p>' if a.get('de_notu') else ''}</details>
<details><summary>Teknik göstergeler</summary>{tablo(teknik(d, s))}</details>
<details><summary>Grafik yorumu</summary><ul>{yorumlar}</ul></details>
<details><summary>Haberler</summary><ul>{liste}</ul></details></article>"""


STIL = """:root{color-scheme:dark}*{box-sizing:border-box}
body{font-family:system-ui,sans-serif;max-width:640px;margin:auto;padding:16px 16px 90px;background:#0b0f14;color:#e7e9ea;line-height:1.45}
h1{margin:4px 0;font-size:28px}a{color:#6cb6ff;text-decoration:none}small{color:#8b98a5}
article,.r{background:#161d26;border:1px solid #263241;border-radius:18px;padding:16px;margin:16px 0}
header{display:flex;align-items:center;gap:10px}h2{margin:0;font-size:22px}
.no{background:#2563eb;border-radius:50%;width:28px;height:28px;display:grid;place-items:center;font-size:14px}
.f{margin-left:auto;text-align:right;display:flex;flex-direction:column}.f b{font-size:20px}
.f span{font-size:13px}.art{color:#3ddc84}.eks{color:#ff6b6b}
.cubuk{display:flex;gap:5px;margin-top:12px}.cubuk i{flex:1;height:8px;border-radius:9px}.d{background:#3ddc84}.b{background:#2d3a47}
.rz{display:flex;flex-wrap:wrap;gap:6px;margin:8px 0}.rz span{background:#0f151d;border:1px solid #263241;border-radius:999px;padding:3px 10px;font-size:12px;color:#8b98a5}.rz b{color:#e7e9ea}
.sv{display:grid;grid-template-columns:repeat(2,1fr);gap:8px;margin:10px 0}
.sv div{background:#0f151d;border-radius:10px;padding:8px;display:flex;flex-direction:column;justify-content:space-between}.sv small{font-size:11px}
details{border-top:1px solid #263241;padding:10px 0 0;margin-top:10px}summary{cursor:pointer;font-weight:600}
ul{padding:0;list-style:none}li{margin:10px 0;font-size:14px}li small{display:block}
.o{display:flex;justify-content:space-between;gap:12px}
.ts{overflow-x:auto}table{width:100%;border-collapse:collapse;margin:10px 0;font-size:13px}td,th{padding:6px 4px;text-align:right;border-bottom:1px solid #263241;vertical-align:top;white-space:nowrap}td:first-child,th:first-child{text-align:left;white-space:normal}
form{display:flex;gap:8px;margin-top:10px}input,button{font:inherit;border-radius:10px;border:1px solid #263241;padding:10px}input{flex:1;min-width:0;background:#0f151d;color:#e7e9ea;text-transform:uppercase}button{background:#2563eb;color:#fff;border:0;cursor:pointer}
#sonuc article{margin-bottom:0}section[hidden]{display:none}
nav{position:fixed;left:0;right:0;bottom:0;display:flex;background:#121922;border-top:1px solid #263241;padding:6px 0 calc(6px + env(safe-area-inset-bottom))}
nav a{flex:1;display:flex;flex-direction:column;align-items:center;font-size:20px;color:#8b98a5}nav span{font-size:12px}nav a.secili{color:#6cb6ff;font-weight:700}
.u,.t{padding:12px;border-radius:12px;font-size:14px}.u{background:#3a2e0b;border:1px solid #a37f12;color:#ffe7a3}
.t{background:#3b1418;border:1px solid #a3303a}"""


SEKME = """<script>
function sekme() {
  const kimlik = ['liste', 'ara-sayfa', 'defter', 'testler'];
  const secili = kimlik.includes(location.hash.slice(1)) ? location.hash.slice(1) : 'liste';
  for (const k of kimlik) document.getElementById(k).hidden = k !== secili;
  for (const a of document.querySelectorAll('nav a')) a.classList.toggle('secili', a.hash === '#' + secili);
  window.scrollTo(0, 0);
}
addEventListener('hashchange', sekme);
sekme();
</script>"""


def _segment_mesafe(px, py, x1, y1, x2, y2):
    dx, dy = x2 - x1, y2 - y1
    uzunluk2 = dx * dx + dy * dy
    if uzunluk2 == 0:
        return math.hypot(px - x1, py - y1)
    t = max(0.0, min(1.0, ((px - x1) * dx + (py - y1) * dy) / uzunluk2))
    return math.hypot(px - (x1 + t * dx), py - (y1 + t * dy))


def _png_ikon_yaz(yol, boyut):
    """Ek kütüphane olmadan anti-aliased RGBA PNG uygulama ikonu üretir."""
    noktalar = [(0.20, 0.68), (0.38, 0.54), (0.54, 0.60), (0.78, 0.30)]
    cubuklar = [
        (0.20, 0.58, 0.30, 0.80, (30, 58, 95)),
        (0.42, 0.48, 0.52, 0.80, (37, 99, 235)),
        (0.64, 0.34, 0.74, 0.80, (37, 99, 235)),
    ]
    cizgi_kalinlik = 0.042
    yumusak = 1.6 / boyut
    ham = bytearray()
    for iy in range(boyut):
        ham.append(0)  # PNG filter type: None
        py = (iy + 0.5) / boyut
        for ix in range(boyut):
            px = (ix + 0.5) / boyut
            # Arka plan (maskable için tam yüzey, hafif dikey geçişli koyu lacivert)
            r = 14 + py * 6
            g = 20 + py * 8
            b = 29 + py * 12
            # Hafif yuvarlatılmış iç çerçeve
            cx, cy = max(abs(px - 0.5) - 0.38, 0.0), max(abs(py - 0.5) - 0.38, 0.0)
            kutu_d = math.hypot(cx, cy) - 0.08
            if abs(kutu_d) < 0.008:
                alfa = max(0.0, 1.0 - abs(kutu_d) / 0.008) * 0.65
                r = r * (1 - alfa) + 38 * alfa
                g = g * (1 - alfa) + 50 * alfa
                b = b * (1 - alfa) + 65 * alfa
            # Arka plan sütunları
            for x1, y1, x2, y2, (cr, cg, cb) in cubuklar:
                if x1 <= px <= x2 and y1 <= py <= y2:
                    r = r * 0.45 + cr * 0.55
                    g = g * 0.45 + cg * 0.55
                    b = b * 0.45 + cb * 0.55
            # Yükseliş çizgisi
            d = min(
                _segment_mesafe(px, py, *noktalar[i], *noktalar[i + 1])
                for i in range(len(noktalar) - 1)
            )
            alfa_cizgi = max(0.0, min(1.0, (cizgi_kalinlik - d) / yumusak + 0.5))
            # Uç nokta vurgusu
            d_ok = math.hypot(px - noktalar[-1][0], py - noktalar[-1][1])
            alfa_nokta = max(0.0, min(1.0, (0.068 - d_ok) / yumusak + 0.5))
            alfa = max(alfa_cizgi, alfa_nokta)
            if alfa > 0:
                r = r * (1 - alfa) + 61 * alfa
                g = g * (1 - alfa) + 220 * alfa
                b = b * (1 - alfa) + 132 * alfa
            ham.extend((int(r), int(g), int(b), 255))

    def _parca(tip, veri):
        return (
            struct.pack(">I", len(veri))
            + tip
            + veri
            + struct.pack(">I", zlib.crc32(tip + veri) & 0xFFFFFFFF)
        )

    ihdr = struct.pack(">IIBBBBB", boyut, boyut, 8, 6, 0, 0, 0)
    png = b"\x89PNG\r\n\x1a\n" + _parca(b"IHDR", ihdr) + _parca(b"IDAT", zlib.compress(bytes(ham), 9)) + _parca(b"IEND", b"")
    with open(yol, "wb") as f:
        f.write(png)


def ikon_olustur(dizin="site"):
    """PWA ve tarayıcı için SVG + 192/512 PNG ikonları üretir."""
    os.makedirs(dizin, exist_ok=True)
    svg = (
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 512 512">'
        '<rect width="512" height="512" rx="96" fill="#121922"/>'
        '<rect x="28" y="28" width="456" height="456" rx="76" fill="none" stroke="#263241" stroke-width="6"/>'
        '<rect x="102" y="297" width="52" height="113" rx="10" fill="#1e3a5f" opacity="0.8"/>'
        '<rect x="215" y="246" width="52" height="164" rx="10" fill="#2563eb" opacity="0.65"/>'
        '<rect x="328" y="174" width="52" height="236" rx="10" fill="#2563eb" opacity="0.75"/>'
        '<polyline points="102,348 195,276 276,307 399,154" fill="none" stroke="#3ddc84" '
        'stroke-width="38" stroke-linecap="round" stroke-linejoin="round"/>'
        '<circle cx="399" cy="154" r="32" fill="#3ddc84"/>'
        "</svg>"
    )
    with open(os.path.join(dizin, "icon.svg"), "w", encoding="utf-8") as f:
        f.write(svg)
    for boyut in (192, 512):
        _png_ikon_yaz(os.path.join(dizin, f"icon-{boyut}.png"), boyut)


def sayfa(adaylar, toplam_uyan, sinyal, hepsi, tarih, taranan, vade, arama, defter, yaris, xu_getiriler=None):
    xu_getiriler = xu_getiriler or {}
    xu_10 = xu_getiriler.get(10, pd.Series(dtype=float))

    def ozet(x):
        if len(x) == 0:
            return "veri yok"
        return (
            f"her 100 işlemde kazanan {(x > 0).mean() * 100:.0f}, "
            f"işlem başı ort. %{x.mean() * 100:+.2f} (medyan %{x.median() * 100:+.2f})"
        )

    if len(sinyal) == 0:
        baslik = "⚠️ Bu kural için yeterli geçmiş test verisi bulunamadı."
    elif sinyal.mean() <= 0:
        baslik = "⚠️ Dikkat: Bu kural geçmişte para kaybettirdi. Listeye bakıp alım yapma."
    elif len(hepsi) and sinyal.mean() <= hepsi.mean():
        baslik = "⚠️ Bu kural artıda ama kuralsız alımdan daha kötü performans gösterdi."
    elif len(xu_10) and sinyal.mean() <= xu_10.mean():
        baslik = "⚠️ Bu kural artıda ama aynı vadede BIST 100'ün gerisinde kaldı."
    else:
        baslik = "Kural geçmişte artıda ve kıyasların üstünde, ama gelecek için garanti değil."

    xu_satir = (
        f"<br>BIST 100 (XU100): {ozet(xu_10)}"
        if len(xu_10) else ""
    )

    if adaylar:
        kartlar = "".join(kart(i, a) for i, a in enumerate(adaylar, 1))
        if toplam_uyan > len(adaylar):
            kartlar = (
                f"<p><small>Koşulu sağlayan <b>{toplam_uyan}</b> hisse arasından en yüksek puanlı "
                f"ve hacimli <b>{len(adaylar)}</b> hisse listeleniyor.</small></p>" + kartlar
            )
    else:
        kartlar = (
            f'<div class="r">Bugün {MIN_PUAN}/4 ve üzeri puan alan likit hisse bulunmadı. '
            "Diğer hisseleri <b>Ara</b> sekmesinden inceleyebilirsiniz.</div>"
        )

    return f"""<!doctype html><html lang="tr"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<meta name="theme-color" content="#0b0f14">
<meta name="mobile-web-app-capable" content="yes">
<meta name="apple-mobile-web-app-capable" content="yes">
<link rel="icon" type="image/svg+xml" href="icon.svg">
<link rel="apple-touch-icon" href="icon-192.png">
<link rel="manifest" href="manifest.json"><title>BIST Tarama</title>
<style>{STIL}</style></head><body>
<h1>📈 BIST Tarama</h1><small>Veri günü: {tarih} · {taranan} hisse tarandı · {toplam_uyan} hisse koşulu sağlıyor</small>
<section id="liste">
<div class="u"><b>{baslik}</b><br><br>10 gün tutulsaydı<br>Bu kural: {ozet(sinyal)}<br>Kuralsız alım: {ozet(hepsi)}{xu_satir}</div>
<div class="r"><details style="border:0;margin:0;padding:0"><summary>Nasıl okunur?</summary><ul>
<li><b>Puan çubuğu</b><small>Her yeşil parça sağlanan bir koşul (en az {MIN_PUAN}/4 gerekli). Yükselme ihtimali yüzdesi değildir.</small></li>
<li><b>🎯 Hedef / ⛔ Stop</b><small>Kâr alınacak ve zararı kesilecek fiyat. Hissenin oynaklığından (ATR) hesaplanır; hedefe ulaşacağı anlamına gelmez. 10 günde ikisi de gelmezse kapanışta çıkılır.</small></li>
<li><b>Destek / Direnç</b><small>Son 20 günün en düşük ve en yüksek fiyatı.</small></li>
<li><b>Haber işaretleri</b><small>🟢 olumlu, 🔴 olumsuz, ⚪ belirsiz. Otomatiktir, yanılabilir.</small></li></ul></details></div>
{kartlar}
<p><small>Yatırım tavsiyesi değildir. Veriler ücretsiz kaynaklardan gelir, hatalı veya eksik olabilir.
Test yalnızca bugün işlem gören hisseleri kapsadığı için sonuçlar olduğundan iyi görünebilir.</small></p></section>
<section id="ara-sayfa">{arama}</section>
<section id="defter">{defter}</section>
<section id="testler">{yaris}
{vade_tablosu(vade, xu_getiriler)}</section>
<nav><a href="#liste">📋<span>Liste</span></a><a href="#ara-sayfa">🔍<span>Ara</span></a><a href="#defter">📅<span>Defter</span></a><a href="#testler">🏁<span>Testler</span></a></nav>
{SEKME}</body></html>"""


def main():
    kodlar = hisse_listesi()
    if not kodlar:
        raise SystemExit("Hisse listesi boş döndü.")
    veriler = dict(fiyatlar(kodlar))
    if len(veriler) < len(kodlar) * 0.5:
        raise SystemExit(f"Verinin çoğu inmedi ({len(veriler)}/{len(kodlar)}). Daha sonra tekrar çalıştırın.")
    # Kaynak bazen birkaç hisseye fazladan gün ekliyor; çoğunluğun son gününü esas al.
    gunler = pd.Series([d.index[-1] for d in veriler.values()])
    son_gun = gunler.mode().max()
    try:
        tamamla(veriler, son_seans(), son_gun)
    except Exception as hata:
        print(f"Son seans tamamlanamadı: {hata}")
    gunler = pd.Series([d.index[-1] for d in veriler.values()])
    son_gun = gunler.mode().max()
    print("Son veri günü dağılımı:", gunler.value_counts().head().to_dict())

    xu_getiriler = endeks_getirisi(son_gun)

    hesaplar = {}
    kural_sonuclari = {}
    for kod, d in veriler.items():
        s, kurallar = hesapla(d)
        hesaplar[kod] = s
        kural_sonuclari[kod] = kurallar

    # Piyasa genişliği: 50 günlük ortalamasının üstündeki hisselerin oranı (ilk 50 gün hariç).
    ustunde = pd.DataFrame({
        k: (s["kapanis"] > s["o50"]).where(s["o50"].notna()).astype(float)
        for k, s in hesaplar.items()
    })
    genislik = ustunde.mean(axis=1)

    adaylar = []
    vadeler = {n: ([], []) for n in VADELER}
    tum_kartlar = {}
    yaris = {}
    sinir = son_gun - pd.DateOffset(years=1)

    for kod, d in veriler.items():
        s, kurallar = hesaplar[kod], kural_sonuclari[kod]
        getiriler = vade_getirileri(d, s)
        for ad, maske in kurallar_listesi(d, s, genislik).items():
            for n in (5, 10):
                g = getiriler[n]
                kova = yaris.setdefault(ad, {5: ([], []), 10: ([], [])})[n]
                kova[0].append(g[maske.reindex(g.index).fillna(False).astype(bool)])
                kova[1].append(g)
        for n, g in getiriler.items():
            vadeler[n][0].append(g[s["puan"].reindex(g.index) >= MIN_PUAN])
            vadeler[n][1].append(g)
        son = s.iloc[-1]
        bilgi = dict(
            kod=kod,
            puan=int(son["puan"]),
            d=d,
            s=s,
            kapanis=son["kapanis"],
            gun=f"{d.index[-1]:%d.%m}",
            stop=son["stop"],
            hedef=son["hedef"],
            hacim=son["hacim"],
            rsi=son["rsi"],
            nedenler=[n for n, var in kurallar.iloc[-1].items() if var],
            likit=bool(son["likit"]),
        )
        tum_kartlar[kod] = bilgi
        if d.index[-1] == son_gun and bilgi["likit"] and bilgi["puan"] >= MIN_PUAN:
            adaylar.append(bilgi)

    adaylar.sort(key=lambda x: (x["puan"], float(x["hacim"]) if pd.notna(x["hacim"]) else -1), reverse=True)
    toplam = len(adaylar)
    secilen = adaylar[:10]
    oranlar, de_notu = rasyolar()
    for a in secilen:
        a["rasyo"] = oranlar.get(a["kod"], {})
        a["de_notu"] = de_notu
        a["haber"] = haberler(a["kod"])

    tarih = f"{son_gun:%d.%m.%Y} (güncellendi {datetime.now(ZoneInfo('Europe/Istanbul')):%d.%m %H:%M})"
    os.makedirs("site/h", exist_ok=True)
    ikon_olustur("site")
    gecmis = gecmis_yukle(GECMIS_DOSYA)
    gecmis = gecmis_kaydet(gecmis, son_gun, secilen, hesaplar, veriler, GECMIS_DOSYA)

    for kod, a in tum_kartlar.items():
        ek = "" if a["likit"] else '<p class="t">⚠️ İşlem hacmi düşük: alıp satmak zor olabilir.</p>'
        kopya = dict(a, rasyo=oranlar.get(kod, {}), de_notu=de_notu, haber=a.get("haber", False))
        with open(f"site/h/{kod}.html", "w", encoding="utf-8") as f:
            f.write(ek + kart("🔍", kopya))
    with open("site/manifest.json", "w", encoding="utf-8") as f:
        json.dump(
            {
                "name": "BIST Tarama",
                "short_name": "BIST",
                "start_url": "./",
                "display": "standalone",
                "background_color": "#0b0f14",
                "theme_color": "#0b0f14",
                "icons": [
                    {"src": "icon-192.png", "sizes": "192x192", "type": "image/png", "purpose": "any maskable"},
                    {"src": "icon-512.png", "sizes": "512x512", "type": "image/png", "purpose": "any maskable"},
                    {"src": "icon.svg", "sizes": "any", "type": "image/svg+xml"},
                ],
            },
            f,
            ensure_ascii=False,
        )
    secenekler = "".join(f'<option value="{html.escape(k, quote=True)}">' for k in sorted(tum_kartlar))
    with open("site/index.html", "w", encoding="utf-8") as f:
        f.write(
            sayfa(
                secilen,
                toplam,
                _birles(vadeler[10][0]),
                _birles(vadeler[10][1]),
                tarih,
                len(veriler),
                {n: (_birles(x), _birles(y)) for n, (x, y) in vadeler.items()},
                ARAMA.replace("SECENEKLER", secenekler),
                defter_olustur(gecmis, veriler, hesaplar, son_gun),
                yaris_tablosu(
                    {a: {n: (_birles(x), _birles(y)) for n, (x, y) in v.items()} for a, v in yaris.items()},
                    sinir,
                ),
                xu_getiriler=xu_getiriler,
            )
        )
    print(f"Tamam: {len(veriler)} hisse, {toplam} hisse koşulu sağlıyor")


if __name__ == "__main__":
    main()
