"""
Yapay Zeka Dönem Projesi: Kendi Haritanda Teslimat Ajanı
  1) A*  -> iki nokta arasında en kısa yol
  2) Genetik algoritma -> depodan 8 adresi dolaşıp depoya dönen kısa tur

"""
import csv
import heapq
import itertools
import random
import statistics
from math import radians, sin, cos, asin, sqrt

import matplotlib
matplotlib.use("Agg")          # Colab'da grafiği ekranda görmek için bu satırı sil
import matplotlib.pyplot as plt

# ------------------------------------------------------------------ AYARLAR
OGRENCI_NO = 2322120078         
DEPO = "Universite"
ARA_NOKTALAR = ["Guzelyurt"]   # teslimat adresi olmayan, sadece haritayı bağlayan nokta
POP, NESIL, PC, PM = 50, 200, 0.9, 0.1


# --------------------------------------------------------------- YARDIMCILAR
def haversine(p, q):
    """İki (enlem, boylam) arasındaki kuş uçuşu mesafe (km)."""
    la1, lo1, la2, lo2 = map(radians, [*p, *q])
    d = sin((la2 - la1) / 2) ** 2 + cos(la1) * cos(la2) * sin((lo2 - lo1) / 2) ** 2
    return 2 * 6371 * asin(sqrt(d))


def oku(noktalar_csv="noktalar.csv", yollar_csv="yollar.csv"):
    """CSV'leri okur. Yollar çift yönlüdür."""
    coords = {}
    with open(noktalar_csv, encoding="utf-8") as f:
        for r in csv.DictReader(f):
            coords[r["ad"]] = (float(r["enlem"]), float(r["boylam"]))
    graph = {n: {} for n in coords}
    with open(yollar_csv, encoding="utf-8") as f:
        for r in csv.DictReader(f):
            a, b, km = r["a"], r["b"], float(r["km"])
            graph[a][b] = km
            graph[b][a] = km
    return coords, graph


# ------------------------------------------------------------------------ A*
def astar(graph, baslangic, hedef, h):
    """
    A* araması. f = g + h. Hedef testi düğüm AÇILIRKEN yapılır.
    Eşit f değerinde alfabetik sıradaki düğüm önce açılır.
    Döndürür: (yol listesi, toplam km, açılma sırası)
    """
    g = {baslangic: 0.0}
    ebeveyn = {baslangic: None}
    kuyruk = [(round(h(baslangic), 9), baslangic)]   # (f, ad) -> eşitlikte ad'a göre sıralanır
    acilan = []
    while kuyruk:
        f, n = heapq.heappop(kuyruk)
        if f > round(g[n] + h(n), 9):
            continue                                  # daha iyi bir kayıt var, bu eskimiş
        acilan.append(n)
        if n == hedef:                                # hedef testi: açılırken
            yol = []
            while n is not None:
                yol.append(n)
                n = ebeveyn[n]
            return yol[::-1], g[hedef], acilan
        for m, km in graph[n].items():
            yeni = g[n] + km
            if m not in g or yeni < g[m] - 1e-12:
                g[m] = yeni
                ebeveyn[m] = n
                heapq.heappush(kuyruk, (round(yeni + h(m), 9), m))
    return None, float("inf"), acilan


def h_kus_ucusu(coords):
    """h(n) = n'den hedefe kuş uçuşu mesafe (haversine)."""
    return lambda hedef: (lambda n: haversine(coords[n], coords[hedef]))


def h_sifir(hedef):
    """h = 0 -> A* düşük maliyetli aramaya döner."""
    return lambda n: 0.0


def mesafe_matrisi(graph, dugumler, h_uret):
    """Her düğüm çifti için en kısa yol mesafesi (A* ile). 9 düğümde 36 çift."""
    D = {a: {a: 0.0} for a in dugumler}
    for a, b in itertools.combinations(dugumler, 2):
        _, km, _ = astar(graph, a, b, h_uret(b))
        D[a][b] = D[b][a] = km
    return D


# ------------------------------------------------------- GENETİK ALGORİTMA
def tur_uzunlugu(sira, D, depo):
    """depo -> sıra[0] -> ... -> sıra[-1] -> depo toplam uzunluğu."""
    duraklar = [depo] + list(sira) + [depo]
    return sum(D[duraklar[i]][duraklar[i + 1]] for i in range(len(duraklar) - 1))


def rulet(populasyon, uygunluk, rng):
    """Rulet seçimi: uygunluğu yüksek olan daha çok şans bulur."""
    r = rng.uniform(0, sum(uygunluk))
    toplam = 0.0
    for birey, f in zip(populasyon, uygunluk):
        toplam += f
        if toplam >= r:
            return birey
    return populasyon[-1]


def sirali_caprazlama(p1, p2, rng):
    """Sıralı çaprazlama (OX): p1'den bir parça al, kalanı p2'deki sıraya göre doldur."""
    n = len(p1)
    a, b = sorted(rng.sample(range(n), 2))
    cocuk = [None] * n
    cocuk[a:b + 1] = p1[a:b + 1]
    kalan = [g for g in (p2[b + 1:] + p2[:b + 1]) if g not in cocuk[a:b + 1]]
    for i, g in enumerate(kalan):
        cocuk[(b + 1 + i) % n] = g
    return cocuk


def mutasyon(birey, pm, rng):
    """pm olasılıkla iki genin yerini değiştirir."""
    if rng.random() < pm:
        i, j = rng.sample(range(len(birey)), 2)
        birey[i], birey[j] = birey[j], birey[i]
    return birey


def genetik(D, adresler, seed, pm=PM, depo=DEPO, pop_boyut=POP, nesil=NESIL, pc=PC):
    """
    Döndürür: (en iyi sıra, en iyi uzunluk, nesil başına en iyi, nesil başına ortalama)
    Birey = adreslerin bir sıralaması (permütasyon). Uygunluk f = 1 / tur uzunluğu.
    """
    rng = random.Random(seed)
    pop = [rng.sample(adresler, len(adresler)) for _ in range(pop_boyut)]
    en_iyi_gecmis, ortalama_gecmis = [], []
    for nsl in range(nesil):
        uzunluk = [tur_uzunlugu(b, D, depo) for b in pop]
        en_iyi_gecmis.append(min(uzunluk))
        ortalama_gecmis.append(sum(uzunluk) / len(uzunluk))
        if nsl == nesil - 1:
            break
        uygunluk = [1 / u for u in uzunluk]
        yeni = [list(pop[uzunluk.index(min(uzunluk))])]       # elitizm: en iyi aynen geçer
        while len(yeni) < pop_boyut:
            p1, p2 = rulet(pop, uygunluk, rng), rulet(pop, uygunluk, rng)
            if rng.random() < pc:
                c1, c2 = sirali_caprazlama(p1, p2, rng), sirali_caprazlama(p2, p1, rng)
            else:
                c1, c2 = list(p1), list(p2)
            yeni.append(mutasyon(c1, pm, rng))
            if len(yeni) < pop_boyut:
                yeni.append(mutasyon(c2, pm, rng))
        pop = yeni
    uzunluk = [tur_uzunlugu(b, D, depo) for b in pop]
    i = uzunluk.index(min(uzunluk))
    return pop[i], uzunluk[i], en_iyi_gecmis, ortalama_gecmis


def kaba_kuvvet(D, adresler, depo=DEPO):
    """8! = 40320 sıralamanın hepsini dener -> kesin optimum (ek puan)."""
    en_iyi = min(itertools.permutations(adresler), key=lambda s: tur_uzunlugu(s, D, depo))
    return list(en_iyi), tur_uzunlugu(en_iyi, D, depo)


def deney(D, adresler, pm, depo=DEPO):
    """Genetik algoritmayı 10 kez çalıştırır (seed = OGRENCI_NO + i, i = 0..9)."""
    sonuc = []
    for i in range(10):
        sira, uz, eg, og = genetik(D, adresler, OGRENCI_NO + i, pm, depo)
        sonuc.append((uz, sira, eg, og))
    return sonuc


# ----------------------------------------------------------------- GRAFİKLER
def grafik_gelisim(en_iyi, ortalama, dosya):
    plt.figure(figsize=(7, 4))
    plt.plot(en_iyi, label="En iyi birey")
    plt.plot(ortalama, label="Popülasyon ortalaması")
    plt.xlabel("Nesil")
    plt.ylabel("Tur uzunluğu (km)")
    plt.title("Genetik algoritma: nesle göre tur uzunluğu")
    plt.grid(alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(dosya, dpi=150)
    plt.close()


def grafik_harita(coords, graph, D_graph, sira, dosya, depo=DEPO):
    """Haritayı, yolları ve genetik algoritmanın bulduğu turu çizer."""
    plt.figure(figsize=(9, 6))
    for a in graph:
        for b in graph[a]:
            if a < b:
                plt.plot([coords[a][1], coords[b][1]], [coords[a][0], coords[b][0]],
                         color="lightgray", lw=1, zorder=1)
    duraklar = [depo] + list(sira) + [depo]
    for i in range(len(duraklar) - 1):
        yol, _, _ = astar(graph, duraklar[i], duraklar[i + 1], h_kus_ucusu(coords)(duraklar[i + 1]))
        for u, v in zip(yol, yol[1:]):
            plt.plot([coords[u][1], coords[v][1]], [coords[u][0], coords[v][0]],
                     color="crimson", lw=2.2, zorder=2)
    for ad, (enlem, boylam) in coords.items():
        renk = "royalblue" if ad == depo else ("gray" if ad in ARA_NOKTALAR else "darkorange")
        plt.scatter(boylam, enlem, s=60, color=renk, zorder=3)
        sira_no = f"{list(sira).index(ad) + 1}. " if ad in sira else ""
        plt.annotate(sira_no + ad, (boylam, enlem), xytext=(4, 4), textcoords="offset points", fontsize=8)
    plt.title("Teslimat turu (mavi: depo, turuncu: adres, kırmızı: izlenen yollar)")
    plt.xlabel("Boylam")
    plt.ylabel("Enlem")
    plt.tight_layout()
    plt.savefig(dosya, dpi=150)
    plt.close()


# ------------------------------------------------------------------ TESTLER
def testler():
    """Örnekşehir test haritası: sonuçlar ödevdeki tabloyla aynı çıkmalı."""
    yollar = [("S", "A", 5), ("S", "B", 5), ("A", "C", 4), ("A", "E", 8), ("B", "C", 5),
              ("B", "D", 4), ("C", "E", 4), ("D", "E", 5), ("D", "F", 4), ("E", "G", 5),
              ("F", "G", 4)]
    graph = {n: {} for n in "SABCDEFG"}
    for a, b, km in yollar:
        graph[a][b] = graph[b][a] = km
    hdeg = {"S": 15, "A": 13, "B": 11, "C": 9, "D": 7, "E": 5, "F": 3, "G": 0}

    yol, km, ac = astar(graph, "S", "G", lambda n: hdeg[n])
    assert yol == list("SBDFG") and km == 17 and ac == list("SBDFG"), (yol, km, ac)
    print("TEST 1 (A*, h = kuş uçuşu): S-B-D-F-G 17 km, açılan:", " ".join(ac), f"({len(ac)} düğüm)  OK")

    yol, km, ac = astar(graph, "S", "G", lambda n: 0.0)
    assert yol == list("SBDFG") and km == 17 and ac == list("SABCDEFG"), (yol, km, ac)
    print("TEST 2 (A*, h = 0):         S-B-D-F-G 17 km, açılan:", " ".join(ac), f"({len(ac)} düğüm)  OK")

    D = mesafe_matrisi(graph, list("SABFG"), h_sifir)
    sira, uz, _, _ = genetik(D, list("ABFG"), seed=1, pm=PM, depo="S")
    assert abs(uz - 35) < 1e-9, uz
    print("TEST 3 (tur): S -", " - ".join(sira), "- S =", uz, "km  OK")


# --------------------------------------------------------------------- ANA
def main():
    print("=== Örnekşehir testleri ===")
    testler()

    print("\n=== Kendi haritam ===")
    coords, graph = oku()
    adresler = sorted(set(coords) - {DEPO} - set(ARA_NOKTALAR))
    print("Nokta sayısı:", len(coords), "| yol sayısı:", sum(len(v) for v in graph.values()) // 2,
          "| adresler:", len(adresler))

    # veri kontrolü: yol km'si kuş uçuşundan kısa olamaz (aksi halde h kabul edilebilir olmaz)
    for a in graph:
        for b, km in graph[a].items():
            assert km >= haversine(coords[a], coords[b]) - 1e-9, f"{a}-{b} yolu kuş uçuşundan kısa!"

    # A*: depodan her adrese, h = kuş uçuşu ve h = 0
    print("\n--- A* sonuçları (depo -> adres) ---")
    print(f"{'Adres':15s}{'km':>6s}  {'h ile açılan':>13s}  {'h=0 ile açılan':>15s}   Yol")
    satirlar = []
    for ad in adresler:
        yol1, km1, ac1 = astar(graph, DEPO, ad, h_kus_ucusu(coords)(ad))
        yol0, km0, ac0 = astar(graph, DEPO, ad, h_sifir(ad))
        assert abs(km1 - km0) < 1e-9
        print(f"{ad:15s}{km1:6.1f}  {len(ac1):13d}  {len(ac0):15d}   {'-'.join(yol1)}")
        satirlar.append([ad, round(km1, 2), len(ac1), len(ac0), "-".join(yol1)])
    with open("astar_tablo.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["adres", "km", "acilan_h_kus_ucusu", "acilan_h_0", "yol"])
        w.writerows(satirlar)
    topla_h = sum(s[2] for s in satirlar)
    topla_0 = sum(s[3] for s in satirlar)
    print(f"Toplam açılan düğüm: h ile {topla_h}, h = 0 ile {topla_0}")

    # 36 çift mesafe (A* ile)
    D = mesafe_matrisi(graph, [DEPO] + adresler, h_kus_ucusu(coords))

    # kesin optimum (kaba kuvvet)
    opt_sira, opt = kaba_kuvvet(D, adresler)
    print(f"\n--- Kaba kuvvet (8! = 40320 sıralama) ---\nOptimum tur: {opt:.1f} km")
    print("Sıra:", DEPO, "-", " - ".join(opt_sira), "-", DEPO)

  
    # deney: pm = 0.1 ve pm = 0
    print("\n--- Genetik algoritma deneyi (10 çalıştırma) ---")
    sonuclar = {}

    for pm in (PM, 0.0):
        s = deney(D, adresler, pm)
        sonuclar[pm] = s

        uz = [x[0] for x in s]
        optta = sum(1 for u in uz if abs(u - opt) < 1e-9)

        # Her çalıştırmada optimuma ilk ulaşılan nesli bul
        optimum_nesilleri = []

        for x in s:
            eg = x[2]
            bulunan = next(
                (j + 1 for j, deger in enumerate(eg)
                 if abs(deger - opt) < 1e-9),
                None
            )
            optimum_nesilleri.append(bulunan)

        print(f"\npm = {pm}")
        print("En iyi tur:", min(uz))
        print("Ortalama tur:", statistics.mean(uz))
        print("Optimuma ulaşan:", optta, "/10")
        print("Optimum nesilleri:", optimum_nesilleri)
        print("Ortalama optimum nesli:",
              statistics.mean(optimum_nesilleri))
        print("Medyan optimum nesli:",
              statistics.median(optimum_nesilleri))


    # grafikler (1. çalıştırma, pm = 0.1)
    uz0, sira0, eg0, og0 = sonuclar[PM][0]
    grafik_gelisim(eg0, og0, "ga_grafik.png")
    en_iyi_i = min(range(10), key=lambda i: sonuclar[PM][i][0])
    grafik_harita(coords, graph, D, sonuclar[PM][en_iyi_i][1], "tur_haritasi.png")
    print("\nGrafikler kaydedildi: ga_grafik.png, tur_haritasi.png")
    print("En iyi tur:", DEPO, "-", " - ".join(sonuclar[PM][en_iyi_i][1]), "-", DEPO,
          f"= {sonuclar[PM][en_iyi_i][0]:.1f} km")


if __name__ == "__main__":
    main()
